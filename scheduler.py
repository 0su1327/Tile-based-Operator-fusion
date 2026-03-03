from __future__ import annotations

import collections
import dataclasses
import functools
import inspect
import itertools
import logging
import math
import operator
import os
import pprint
import textwrap
import traceback
import typing
from collections import Counter, defaultdict, deque, deque
from typing import Any, Callable, Generic, Optional, TYPE_CHECKING, TypeVar, Union, Dict, List, Tuple

from torch.arch import arch_A100
from .memory import estimate_peak_memory, prepare_planning_info

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

import sympy
import pprint
import re

import torch
import torch._inductor.async_compile  # noqa: F401 required to warm up AsyncCompile pools
from torch._dynamo.utils import counters, dynamo_timed
from torch._inductor.codecache import LambdaFuture, PyCodeCache
from torch._inductor.metrics import get_metric_table, is_metric_table_enabled
from torch.fx.experimental.symbolic_shapes import free_symbols
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.symbol import free_symbol_is_type, symbol_is_type, SymT
from torch.utils._triton import has_triton

from . import comms, config, dependencies, ir, metrics
from .analyze_preserves_zero_mask import can_codegen_without_upcasts
from .codegen.common import BackendFeature, get_scheduling_for_device, Kernel
from .comm_analysis import estimate_nccl_collective_runtime
from .dependencies import Dep, MemoryDep, StarDep, WeakDep
from .exc import GPUTooOldForTriton, TritonMissing
from .fx_utils import count_flops_fx, countable_fx
from .ir import (
    get_device_type,
    GraphPartitionSignature,
    MultiOutput,
    MultiOutputLayout,
    NoneLayout,
)
from .loop_body import LoopBody
from .memory import MemoryPlanningInfoForBuffer, MemoryPlanningInfoForNode
from .runtime.runtime_utils import green_text, red_text
from .sizevars import SimplifyIndexing, SizeVarAllocator
from .utils import (
    cache_on_self,
    cmp,
    device_need_guard,
    get_device_tflops,
    get_dtype_size,
    get_gpu_dram_gbps,
    GraphPartitionMap,
    IndentedBuffer,
    is_collective,
    is_cudagraph_unsafe_op,
    is_gpu,
    is_multi_outputs_template,
    is_output_of_multi_outputs_template,
    is_wait,
    sympy_product,
)
from .virtualized import V
from itertools import product
import copy

log = logging.getLogger(__name__)
fusion_log = torch._logging.getArtifactLogger(__name__, "fusion")
loop_ordering_log = torch._logging.getArtifactLogger(__name__, "loop_ordering")

PartitionType = list["BaseSchedulerNode"]


@dataclasses.dataclass
class SchedulerBuffer:
    scheduler: Scheduler
    node: ir.Buffer
    defining_op: Optional[BaseSchedulerNode]
    users: list[NodeUser] = dataclasses.field(default_factory=list)
    mpi_buffer: MemoryPlanningInfoForBuffer = dataclasses.field(
        default_factory=MemoryPlanningInfoForBuffer
    )

    def defining_op_name(self) -> str:
        op = self.defining_op
        assert op is not None
        return op.get_name()

    def __hash__(self) -> int:
        return hash(self.node.name)

    def debug_str(self) -> str:
        result = IndentedBuffer()
        name = self.get_name()
        result.writeline(f"{name}: {type(self.node).__name__}")
        result.writeline(f"{name}.layout = {self.node.layout}")
        if self.get_aliases():
            result.writeline(f"{name}.aliases = {pformat(self.get_aliases())}")
        if self.get_mutations():
            result.writeline(f"{name}.mutations = {pformat(self.get_mutations())}")

        if len(self.users) <= 1:
            result.writeline(f"{name}.users = {self.users}")
        else:
            result.writeline(f"{name}.users = [")
            with result.indent(1):
                for user in self.users:
                    result.writeline(f"{user},")
            result.writeline("]")
        return result.getrawvalue()

    def get_name(self) -> str:
        return self.node.get_name()

    def allocate(self) -> None:
        assert self.node is not None
        if not self.node.should_allocate():
            return

        if (
            self.node.get_inputs_that_alias_output()
            or self.node.get_mutation_names()
            or isinstance(self.node.get_output_spec(), ir.CommBufferLayout)
        ):
            V.graph.wrapper_code.codegen_allocation(self.node)
            return

        # hacky check for if V.kernel is a real kernel or NullHandler
        if (
            hasattr(V.kernel, "args")
            and self.get_name() in V.kernel.inplace_update_buffers
        ):
            input_buffer: Union[ir.DonatedBuffer, ir.Buffer]
            input_buffer_name = V.kernel.inplace_update_buffers[self.get_name()]
            if input_buffer_name in self.scheduler.name_to_donated_buffer:
                input_buffer = self.scheduler.name_to_donated_buffer[
                    input_buffer_name
                ].node
            else:
                input_buffer = self.scheduler.name_to_buf[input_buffer_name].node
            V.graph.wrapper_code.codegen_inplace_reuse(
                input_buffer,
                self.node,
            )
        else:
            V.graph.wrapper_code.codegen_allocation(self.node)

    def can_free(self) -> bool:
        # There's no real allocated buffer, no need to free it
        assert self.node is not None
        if isinstance(self.node.layout, ir.NoneLayout) or is_multi_outputs_template(
            self.node
        ):
            return False
        for use in self.users:
            if isinstance(use.node, OutputNode):
                return False
        return True

    def set_users(self, users: list[NodeUser]) -> None:
        # deduplicate
        result: dict[int, NodeUser] = {}
        for use in users:
            if id(use.node) in result:
                result[id(use.node)] = use.merge(result[id(use.node)])
            else:
                result[id(use.node)] = use
        self.users = list(result.values())

    def get_aliases(self) -> Sequence[str]:
        assert self.node is not None
        return self.node.get_inputs_that_alias_output()

    def get_mutations(self) -> Sequence[str]:
        assert self.node is not None
        return self.node.get_mutation_names()

    def get_device(self) -> Optional[torch.device]:
        return self.node.get_output_spec().get_device()


@dataclasses.dataclass
class SchedulerDonatedBuffer(SchedulerBuffer):
    defining_op: Optional[BaseSchedulerNode] = None


class BaseSchedulerNode:
    group: tuple[torch.device, tuple[tuple[sympy.Expr, ...], ...]]
    read_writes: dependencies.ReadWrites
    unmet_dependencies: OrderedSet[Dep]
    # .min_order and .max_order are only relevant for "grouped" nodes such as FusedSchedulerNode.
    # e.g. if the FusedSchedulerNode includes nodes (op_1, op_2, op_3), and op_X is X-th node
    # in `self.scheduler.nodes`, then for this FusedSchedulerNode, .min_order is 1 and .max_order is 3.
    # For non-"grouped" nodes (i.e. regular SchedulerNode),
    # .min_order = .max_order = X if this node is X-th node in `self.scheduler.nodes`.
    min_order: int
    max_order: int
    mpi_node: MemoryPlanningInfoForNode

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler: Scheduler = scheduler
        self.debug_device_str: Callable[[BaseSchedulerNode], list[str]] = (
            lambda *args, **kwargs: []
        )

    def _init_from_node(self, node: ir.Operation) -> None:
        self.node: Optional[ir.Operation] = node
        self.ancestors: OrderedSet[str] = OrderedSet()
        self.last_usage = OrderedSet[
            str
        ]()  # buffers that won't be used after this kernel
        self.written = False
        self.outputs: list[SchedulerBuffer] = [
            SchedulerBuffer(
                scheduler=self.scheduler,
                node=output,
                defining_op=self,
            )
            for output in node.get_outputs()
        ]
        self.outputs_by_name: dict[str, SchedulerBuffer] = {
            buf.get_name(): buf for buf in self.outputs
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.get_name()!r})"

    def debug_str(self) -> str:
        """Longer form printout for trace logs"""
        name = self.get_name()
        buf = IndentedBuffer()
        buf.splice(
            f"""\
{name}: {type(self).__name__}({type(getattr(self, "node", None)).__name__})
{name}.writes = {pformat(self.read_writes.writes)}
{name}.unmet_dependencies = {pformat(self.unmet_dependencies)}
{name}.met_dependencies = {pformat(self.read_writes.reads - self.unmet_dependencies)}
{name}.outputs = [
        """
        )
        with buf.indent():
            for out in self.get_outputs():
                buf.splice(out.debug_str())
        buf.writeline("]")

        try:
            buf.splice(self.debug_str_extra())
        except Exception:
            log.warning("Ignoring error in debug_str()", exc_info=True)

        return buf.getrawvalue().rstrip()

    def debug_str_extra(self) -> str:
        return ""

    def _debug_str_for_device(self) -> list[str]:
        return self.debug_device_str(self)

    def debug_str_short(self) -> str:
        maybe_data = getattr(self.node, "data", None)
        data_str = ""
        if isinstance(maybe_data, torch._inductor.ir.Pointwise):
            data_str = ", " + maybe_data.str_helper(
                [maybe_data.get_size()], shorten=False, multiline=False
            )
        elif isinstance(maybe_data, torch._inductor.ir.Reduction):
            data_str = ", " + maybe_data.str_helper(
                [maybe_data.get_reduction_size(), maybe_data.get_reduction_type()],
                shorten=False,
                multiline=False,
            )
        return f"{self}{data_str}"

    def log_details(self) -> None:
        log.info(
            "%s: unmet_dependencies = %s, writes = %s",
            self,
            self.unmet_dependencies,
            self.read_writes.writes,
        )

    def reorder_loops_by_dep_pair(
        self, self_dep: MemoryDep, other_dep: MemoryDep
    ) -> None:
        return

    def update_mutated_names(self, renames: dict[str, str]) -> None:
        self.set_read_writes(self.read_writes.rename(renames))

    def add_fake_dep(self, dep: Dep) -> None:
        self.set_read_writes(self.read_writes.with_read(dep))

    def has_aliasing_or_mutation(self) -> bool:
        return any(
            buf.get_aliases() or buf.get_mutations() for buf in self.get_outputs()
        )

    def set_read_writes(self, rw: dependencies.ReadWrites) -> None:
        self.read_writes = rw
        self.unmet_dependencies = self.read_writes.reads
        self.prune_deps()

    def set_last_usage(
        self, future_used_buffers: OrderedSet[str], mutation_real_name: dict[str, str]
    ) -> None:
        used_buffers = self.used_or_aliased_buffer_names()
        used_buffers = OrderedSet(mutation_real_name.get(k, k) for k in used_buffers)
        self.last_usage = used_buffers - future_used_buffers

    def mark_run(self) -> None:
        for buf in self.outputs:
            buf.allocate()

    def used_buffer_names(self) -> OrderedSet[str]:
        return OrderedSet(
            dep.name
            for dep in itertools.chain(self.read_writes.reads, self.read_writes.writes)
        )

    def used_or_aliased_buffer_names(self) -> OrderedSet[str]:
        used_names: OrderedSet[str] = OrderedSet()

        deps = [
            dep.name
            for dep in itertools.chain(self.read_writes.reads, self.read_writes.writes)
        ]
        while len(deps) > 0:
            dep = deps.pop()
            used_names.add(dep)
            if V.graph.name_to_buffer.get(dep):
                deps.extend(
                    alias
                    for alias in V.graph.name_to_buffer[
                        dep
                    ].get_inputs_that_alias_output()
                    if alias not in used_names
                )
        return used_names

    def prune_deps(self) -> None:
        self.unmet_dependencies = OrderedSet(
            dep
            for dep in self.unmet_dependencies
            if dep.name not in self.scheduler.available_buffer_names
        )

    def prune_weak_deps(self) -> None:
        # Prune weak dependencies on operations that have been removed
        def should_prune(dep: Dep) -> bool:
            if not isinstance(dep, WeakDep):
                return False
            op_name = self.scheduler.name_to_buf[dep.name].defining_op_name()
            return op_name in V.graph.removed_operations

        to_remove = OrderedSet(
            dep for dep in self.read_writes.reads if should_prune(dep)
        )
        self.set_read_writes(self.read_writes.remove_reads(to_remove))

    def prune_redundant_deps(
        self, name_to_fused_node: dict[str, BaseSchedulerNode]
    ) -> None:
        _prune_redundant_deps(self, name_to_fused_node, self.scheduler.name_to_buf)

    def get_name(self) -> str:
        assert self.node is not None
        return self.node.get_operation_name()

    def get_first_name(self) -> str:
        return self.get_name()

    @cache_on_self
    def get_operation_names(self) -> OrderedSet[str]:
        return OrderedSet(node.get_name() for node in self.get_nodes())

    @cache_on_self
    def get_buffer_names(self) -> OrderedSet[str]:
        return OrderedSet(out.get_name() for out in self.outputs)

    @cache_on_self
    def can_codegen_in_low_precision(self) -> bool:
        return all(
            isinstance(n, SchedulerNode)
            and can_codegen_without_upcasts(n, disallow_fp32_ops=True)
            for n in self.get_nodes()
        )

    @cache_on_self
    def can_codegen_without_upcasts(self) -> bool:
        return all(
            isinstance(n, SchedulerNode) and can_codegen_without_upcasts(n)
            for n in self.get_nodes()
        )

    def get_nodes(self) -> Sequence[BaseSchedulerNode]:
        return [self]

    def get_outputs(self) -> Sequence[SchedulerBuffer]:
        return self.outputs

    def get_output(self, buf_name: str) -> SchedulerBuffer:
        return self.outputs_by_name[buf_name]

    def get_device(self) -> Optional[torch.device]:
        assert self.node is not None
        return self.node.get_device()

    def is_cpu(self) -> bool:
        device = self.get_device()
        return device is not None and device.type == "cpu"

    def is_gpu(self) -> bool:
        device = self.get_device()
        return device is not None and is_gpu(device.type)

    def is_reduction(self) -> bool:
        return False

    def is_split_scan(self) -> bool:
        return False

    def is_template(self) -> bool:
        return False

    def is_extern(self) -> bool:
        return False

    def is_foreach(self) -> bool:
        return False

    def can_inplace(self, read_dep: dependencies.Dep) -> bool:
        return False

    def has_side_effects(self) -> bool:
        return False

    def decide_inplace_update(self) -> None:
        """
        Decide if there should be inplace updates for the node
        and record the decision in the active kernel.
        """
        from .codegen.wrapper import can_match_buffer_size

        if not (
            isinstance(self, SchedulerNode)
            and config.inplace_buffers
            and V.graph.has_feature(self.get_device(), BackendFeature.INPLACE_BUFFERS)
            and (
                not isinstance(V.kernel, torch._inductor.codegen.simd.SIMDKernel)
                or getattr(V.kernel, "mutations", None) is not None
            )
            # hacky check for if V.kernel is a real kernel or NullHandler
            and hasattr(V.kernel, "args")
        ):
            return

        # NOTE remove V.graph.removed_operations once deps issue is fixed
        inconsequential_nodes = (
            self.ancestors
            | V.graph.removed_operations
            | self.scheduler.completed_operations
        )

        def single_index_in_fused_node(buf_to_be_inplaced: SchedulerBuffer) -> bool:
            # Inside of NodeUser, we track that the read and write are equivalent
            # before deciding if the use can be inplace.
            # But if that use is fused into a larger kernel, we need to check equivalence
            # of other accesses in fused scheduler node as well.
            fused_node = buf_to_be_inplaced.scheduler.get_fused_node(self)
            buf_name = buf_to_be_inplaced.get_name()
            # Dedup read/writes with equivalent indices
            # TODO - would be nice if we could just cache accesses on ReadWrites,
            # and enforce variant that this class & members are functional..
            deps: OrderedSet[Dep] = OrderedSet()
            for user in buf_to_be_inplaced.users:
                user_node = user.node
                if not isinstance(user_node, BaseSchedulerNode):
                    continue

                if (
                    user_node.get_first_name()
                    not in buf_to_be_inplaced.scheduler.name_to_fused_node
                    or buf_to_be_inplaced.scheduler.get_fused_node(user_node)
                    is not fused_node
                ):
                    continue

                deps |= (
                    o
                    for o in user_node.read_writes.reads_and_writes()
                    if o.name == buf_name
                )
                if len(deps) > 1:
                    return False

            return True

        for buf in self.get_outputs():
            buf_node = buf.node
            assert buf_node is not None
            if (
                not buf_node.should_allocate()
                or buf_node.get_inputs_that_alias_output()
                or buf_node.get_mutation_names()
                or buf.get_name() in V.graph.removed_buffers
            ):
                continue

            for read in self.read_writes.reads:
                input_buf: Optional[Union[SchedulerBuffer, SchedulerDonatedBuffer]]
                if read.name in self.scheduler.name_to_donated_buffer:
                    input_buf = self.scheduler.name_to_donated_buffer[read.name]
                else:
                    input_buf = self.scheduler.name_to_buf.get(read.name)

                if (
                    input_buf
                    and V.graph.wrapper_code.can_reuse(input_buf, self)
                    and not isinstance(input_buf.defining_op, NopKernelSchedulerNode)
                ):
                    assert input_buf.users is not None
                    remaining_uses = [
                        x
                        for x in input_buf.users
                        if x.node.get_name() not in inconsequential_nodes
                    ]
                    if (
                        len(remaining_uses) == 1
                        and remaining_uses[0].can_inplace
                        and remaining_uses[0].node is self
                        and input_buf.node is not None
                        and not isinstance(
                            input_buf.node.get_output_spec(),
                            (
                                ir.NoneLayout,
                                ir.MultiOutputLayout,
                                ir.MutationLayoutSHOULDREMOVE,
                            ),
                        )
                        and not (
                            input_buf.defining_op
                            and isinstance(
                                input_buf.defining_op.node,
                                (ir.FallbackKernel, ir.MultiOutput),
                            )
                            and len(input_buf.node.get_inputs_that_alias_output()) > 0
                        )
                        and can_match_buffer_size(input_buf.node, buf.node)
                        and single_index_in_fused_node(input_buf)
                    ):
                        # if there isn't a triton kernel, then we don't need to call triton-specific things.
                        # but TODO this might be a convenient place to signal to the Collective kernels to inplace
                        # (and, can we make "kernel" less generic of a name?)
                        V.kernel.args.make_inplace(input_buf.get_name(), buf.get_name())
                        # mutations not tracked in cpp kernels
                        if isinstance(
                            V.kernel, torch._inductor.codegen.simd.SIMDKernel
                        ):
                            V.kernel.mutations.add(input_buf.get_name())
                            V.kernel.mutations.add(buf.get_name())

                        V.kernel.inplace_update_buffers[buf.get_name()] = (
                            input_buf.get_name()
                        )
                        break

    def codegen_originating_info(
        self, buffer: IndentedBuffer, only_once: bool = True
    ) -> None:
        if not config.comment_origin:
            return

        if only_once and self.written:
            return
        assert self.node is not None
        origins = self.node.get_origins()
        out_lines = []

        for o in origins:
            if o.op == "output":
                # These are boring and samey
                continue

            out_lines.append("")
            # TODO(voz): Should the pragma be constant somewhere?
            out_lines.append("#pragma CMT ORIGIN:")
            op_info_str = f"#pragma CMT {o.op} {o.target}"
            if "seq_nr" in o.meta:
                op_info_str = op_info_str + f" seq_nr:{o.meta['seq_nr']}"
            out_lines.append(op_info_str)
            if "stack_trace" in o.meta:
                stack_trace = f"{o.meta['stack_trace']}"
                stack_trace_last_line = stack_trace.split("|")[-1]
                out_lines.append(
                    "#pragma CMT "
                    + stack_trace_last_line.replace("{", "{{")
                    .replace("}", "}}")
                    .replace("\n", "\\")
                )
                out_lines.append("#pragma CMT END ORIGIN")
                out_lines.append("")

        if len(out_lines) == 0:
            return

        # TODO(voz): Ostensibly, we should not need this. But there are cases where C++ codegen does
        # not use BracesBuffer, so we have no good indicator of a C++ buffer atm.
        buffer.writelines(out_lines)
        self.written = True

    @cache_on_self
    def get_read_write_buffers_sizes(self) -> int:
        return self.get_read_write_buffers_sizes_impl(
            include_reads=True, include_writes=True
        )

    @cache_on_self
    def get_read_buffer_sizes(self) -> int:
        return self.get_read_write_buffers_sizes_impl(
            include_reads=True, include_writes=False
        )

    @cache_on_self
    def get_write_buffer_sizes(self) -> int:
        return self.get_read_write_buffers_sizes_impl(
            include_reads=False, include_writes=True
        )

    def get_read_write_buffers_sizes_impl(
        self, include_reads: bool, include_writes: bool
    ) -> int:
        return sum(
            self.get_read_write_buffer_accesses(
                include_reads=include_reads, include_writes=include_writes
            ).values(),
            start=0,
        )

    def get_read_write_buffer_accesses(
        self, include_reads: bool, include_writes: bool
    ) -> dict[str, int]:
        """
        Counting the number of bytes accessed for a kernel is
        surprisingly tricky. In particular, there is a differentiation
        between 'theoretical' memory accesses and practical memory
        accesses. For example, a layernorm kernel may actually access an
        input 3 times, but in theory, it only needs to access its input
        once (and may be optimized to do so through say, persistent
        reductions)

        Another example is that even though a buffer is passed in, we may
        not access the entire buffer. This may occur if we are accessing
        a slice of the buffer. Another tricky case is for indirect
        indexing, where the amount of bytes accessed depends on the
        values of the input.

        What this function aims to compute is the memory accesses for
        worst-case inputs, best-case optimization. What this means is
        that for each buffer we compute the amount of potential accesses in two ways and take the minimum.

        1. Numel in ranges multiplied by number of deps the buffer has
        2. The buffer size

        Returns memory accesses per buffer.
        """
        if isinstance(self, NopKernelSchedulerNode):
            return {}
        if isinstance(self, ExternKernelSchedulerNode) and isinstance(
            self.node, MultiOutput
        ):
            # todo: Calculate this - it's kinda annoying.
            return {}
        if (
            isinstance(self, ExternKernelSchedulerNode)
            and isinstance(self.node, ir.FallbackKernel)
            and self.node.op_overload
            is torch._prims.rng_prims.graphsafe_run_with_rng_state
        ):
            return {}

        def try_size_hint(s: sympy.Expr) -> int:
            return V.graph.sizevars.size_hint(s, fallback=0)

        if isinstance(self, SchedulerNode):
            node_numel = try_size_hint(
                sympy_product(self.get_ranges()[0])
                * sympy_product(self.get_ranges()[1]),
            )
        else:
            node_numel = int(1e9)
        buf_accesses = collections.defaultdict(list)

        if include_reads:
            for dep in self.read_writes.reads:
                buf_accesses[dep.name].append(dep)

        if include_writes:
            for dep in self.read_writes.writes:
                buf_accesses[dep.name].append(dep)

        reads = (
            OrderedSet(dep.name for dep in self.read_writes.reads)
            if include_reads
            else OrderedSet()
        )
        writes = (
            OrderedSet(dep.name for dep in self.read_writes.writes)
            if include_writes
            else OrderedSet()
        )

        def is_materialized(buf: str, snodes: Sequence[BaseSchedulerNode]) -> bool:
            users = self.scheduler.name_to_buf[buf].users
            buf_uses = OrderedSet(user.node for user in users)
            return len(buf_uses - OrderedSet(snodes)) > 0

        if isinstance(self, FusedSchedulerNode):
            removed_buffers = OrderedSet(
                dep for dep in writes if not is_materialized(dep, self.snodes)
            )
            writes = writes - removed_buffers
            reads = reads - removed_buffers

        buf_byte_accesses: dict[str, int] = {}

        for buf_name in reads | writes:
            buf_accessed_elems = sum(node_numel for dep in buf_accesses[buf_name])
            buf: Union[ir.Buffer, ir.TensorBox, ir.TorchBindObject]
            if buf_name in V.graph.name_to_buffer:
                buf = V.graph.name_to_buffer[buf_name]
            elif buf_name in V.graph.graph_inputs:
                buf = V.graph.graph_inputs[buf_name]
            else:
                continue

            def get_buf_bytes(
                buf: Optional[Union[ir.Buffer, ir.TensorBox, ir.TorchBindObject]],
            ) -> int:
                if not buf:
                    return 0

                if isinstance(buf, ir.TorchBindObject):
                    return buf.get_buf_bytes()
                elif isinstance(buf.layout, MultiOutputLayout):
                    # Kind of a lazy way to get the MultiOutput nodes corresponding to
                    # a MultiOutputLayout
                    users = self.scheduler.name_to_buf[buf.get_name()].users
                    tot = 0
                    for user in users:
                        assert isinstance(user.node, BaseSchedulerNode)
                        if isinstance(user.node.node, MultiOutput):
                            for sched_buf in user.node.get_outputs():
                                tot += get_buf_bytes(sched_buf.node)
                        else:
                            # Buf is a MultiOutputLayout but not all of its
                            # users are MultiOutputs...
                            # TODO: Figure out what's going on
                            return 0
                    return tot
                elif isinstance(buf.layout, ir.NoneLayout):
                    return sum(
                        get_buf_bytes(V.graph.get_buffer(mut_name))
                        for mut_name in buf.get_mutation_names()
                    )
                else:
                    buf_elems = try_size_hint(sympy_product(buf.get_size()))
                    return get_dtype_size(buf.get_dtype()) * min(
                        buf_accessed_elems, buf_elems
                    )

            buf_bytes = get_buf_bytes(buf)
            if buf_name not in buf_byte_accesses:
                buf_byte_accesses[buf_name] = buf_bytes
            else:
                buf_byte_accesses[buf_name] += buf_bytes

        return buf_byte_accesses

    @cache_on_self
    def estimate_flops(self) -> int | None:
        if self.node is None:
            return None
        fx_node = self.node.get_origin_node()
        if fx_node is None:
            return None
        if not countable_fx(fx_node):
            return None

        flops = count_flops_fx(fx_node)

        resolved_flops = V.graph.sizevars.size_hints((flops,), fallback=0)[0]
        counters["inductor"]["flop_count"] += resolved_flops
        return resolved_flops

    @cache_on_self
    def get_estimated_runtime(self) -> float:
        """
        Returns estimated op runtime in nanoseconds (ns)
        """
        buf = self.get_nodes()[0].get_outputs()[0]
        layout = buf.node.get_output_spec()
        if not is_gpu(get_device_type(layout)):
            # default to no reordering based on runtime
            return 0

        # Collective kernels
        if is_collective(self.node):
            assert isinstance(self.node, ir.IRNode)
            try:
                return estimate_nccl_collective_runtime(self.node)
            except ValueError as e:
                # We don't know how to estimate runtime for this collective,
                # falling back to 0
                log.info(e)
                return 0
            except TypeError as e:
                # this happens when the collective is not of type ir._CollectiveKernel
                log.info(e)
                return 0

        elif is_wait(self.node):
            # ir.Wait is only used for collective ops.
            # The time needed for the collective op is already estimated and considered
            # when we are processing the collective op IR node, so ir.Wait takes 0 time
            # since it doesn't take extra time to get the result after the collective is completed.
            return 0

        dtype = buf.node.maybe_get_dtype()
        try:
            gpu_memory_bandwidth = get_gpu_dram_gbps()
            gpu_flops = get_device_tflops(dtype) * 10**12
            # If cudaGetDeviceProperties returns 0 for gpu_memory_bandwidth or gpu_flops
            # there is a chance to continue execution successfully. Otherwise, it would fail with
            # ZeroDivisionError below.
            if gpu_memory_bandwidth <= 0:
                raise AssertionError(
                    f"gpu_memory_bandwidth cannot be <= 0, but got {gpu_memory_bandwidth}"
                )
            if gpu_flops <= 0:
                raise AssertionError(f"gpu_flops cannot be <= 0, but got {gpu_flops}")
        except Exception:
            return 0

        flops_est = self.estimate_flops()

        if flops_est == 0 or flops_est is None:
            # no flops estimate, so fall back to memory estimate
            return self.get_read_write_buffers_sizes() / gpu_memory_bandwidth

        # TODO(xmfan): find a better heuristic to model FLOPS/latency relationship
        factor = 1.0
        counted_bytes = self.get_read_write_buffers_sizes()
        counted_bytes = 0 if counted_bytes is None else counted_bytes
        compute_time = (factor * flops_est / gpu_flops) * 1e9
        transfer_time = counted_bytes / gpu_memory_bandwidth

        # Return estimated runtime in nanoseconds
        return max(compute_time, transfer_time)

    def get_template_node(self) -> Optional[ir.TemplateBuffer]:
        return None

    def get_template_node_or_throw(self) -> ir.TemplateBuffer:
        template = self.get_template_node()
        assert template is not None
        return template

    @staticmethod
    def get_prologue_template_epilogue(
        nodes: list[BaseSchedulerNode],
    ) -> tuple[list[BaseSchedulerNode], BaseSchedulerNode, list[BaseSchedulerNode]]:
        """
        For the list of nodes, get the prologue, template, and epilogue
        """
        template_index = next(i for i, n in enumerate(nodes) if n.is_template())

        prologue = nodes[:template_index]
        template_node = nodes[template_index]
        epilogue = nodes[template_index + 1 :]
        return prologue, template_node, epilogue


class WhyNoFuse:
    # TODO when we drop support for Python < 3.10, we can use
    # @dataclass(slots=True) instead of manually specifying __slots__.
    __slots__ = ["name1", "name2", "reason", "args"]
    reason: str
    args: tuple[Any, ...]

    def __init__(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> None:
        self.name1 = node1.get_name()
        self.name2 = node2.get_name()

    def __call__(self, reason: str, *args: Any) -> None:
        self.reason = reason
        self.args = args
        fusion_log.debug(self)

    def __str__(self) -> str:
        return f"cannot fuse {self.name1} with {self.name2}: " + (
            self.reason % self.args
        )


def pformat(obj: Any) -> str:
    if isinstance(obj, (OrderedSet, set)):  # noqa: set_linter
        # pformat has trouble with sets of sympy exprs
        obj = sorted(obj, key=str)
    result = pprint.pformat(obj, indent=4)
    if "\n" in result:
        return f"\n{textwrap.indent(result, ' ' * 4)}"
    return result


class OutputNode:
    def __init__(self, dep: StarDep) -> None:
        self.unmet_dependencies = OrderedSet([dep])

    def is_reduction(self) -> bool:
        return False

    def get_inputs_that_alias_output(self) -> Sequence[str]:
        return ()

    def get_name(self) -> str:
        return "OUTPUT"

    __repr__ = get_name


def _prune_redundant_deps(
    node: BaseSchedulerNode,
    name_to_fused_node: dict[str, BaseSchedulerNode],
    name_to_buf: dict[str, SchedulerBuffer],
) -> None:
    """
    Prunes weakdeps intended for mutation ordering
    on an upstream fused node if after fusion there is another dependency
    on the fused upstream node, making the weakdep redundant

    In essence this enforces an ordering on fusions. As fusions occur, weakdeps will
    be incrementally removed, enabling other fusions, ensuring they are fused in order.
    """
    name_to_dep_count: Counter[str] = collections.Counter()

    for dep in node.unmet_dependencies:
        if not isinstance(dep, WeakDep):
            op_name = name_to_buf[dep.name].defining_op_name()
            name_to_dep_count[name_to_fused_node[op_name].get_name()] += 1

    def should_prune(dep: Dep) -> bool:
        if isinstance(dep, WeakDep):
            op_name = name_to_buf[dep.name].defining_op_name()
            is_redundant = name_to_dep_count[name_to_fused_node[op_name].get_name()] > 0
            # These can occur because fused nodes always gather deps from their snodes
            # If B has a weakdep on A
            # B gets fused with C, then any time BC is fused, the weakdep will reappear
            is_self_dep = name_to_fused_node[op_name] == node
            return is_redundant or is_self_dep
        else:
            return False

    deps_to_prune = OrderedSet(
        dep for dep in node.unmet_dependencies if should_prune(dep)
    )

    if deps_to_prune:
        node.unmet_dependencies = node.unmet_dependencies - deps_to_prune
        node.set_read_writes(node.read_writes.remove_reads(deps_to_prune))


class ExternKernelSchedulerNode(BaseSchedulerNode):
    def __init__(self, scheduler: Scheduler, node: ir.Operation) -> None:
        super().__init__(scheduler)
        self._init_from_node(node)
        self.set_read_writes(node.get_read_writes())

    def debug_str_extra(self) -> str:
        return f"{self.get_name()}.node.kernel = {getattr(self.node, 'python_kernel_name', None)}"

    def is_extern(self) -> bool:
        return True

    def has_side_effects(self) -> bool:
        assert self.node is not None
        return hasattr(self.node, "has_side_effects") and self.node.has_side_effects()


class NopKernelSchedulerNode(BaseSchedulerNode):
    def __init__(self, scheduler: Scheduler, node: ir.Operation) -> None:
        super().__init__(scheduler)
        self._init_from_node(node)
        self.set_read_writes(node.get_read_writes())


class SchedulerNode(BaseSchedulerNode):
    _sizes: tuple[Sequence[sympy.Expr], ...]
    _body: LoopBody

    def __init__(
        self,
        scheduler: Scheduler,
        node: Union[ir.ComputedBuffer, ir.TemplateBuffer],
    ) -> None:
        super().__init__(scheduler)
        self._init_from_node(node)
        self._compute_attrs()

    def _compute_attrs(
        self,
        extra_indexing_constraints: Optional[tuple[dict[Any, Any], list[Any]]] = None,
        recompute_sizes_body_func: Optional[Callable[..., Any]] = None,
    ) -> None:
        assert isinstance(self.node, (ir.ComputedBuffer, ir.TemplateBuffer))
        self._sizes, self._body = self.node.simplify_and_reorder(
            extra_indexing_constraints=extra_indexing_constraints,
            recompute_sizes_body_func=recompute_sizes_body_func,
        )

        device = self.node.get_device_or_error()
        group_fn = self.scheduler.get_backend(device).group_fn
        self.group = (device, group_fn(self._sizes))

        # Don't normalize since normalization will merge loops which
        # makes it hard to decide new loop orders.
        should_normalize = not config.loop_ordering_after_fusion or not is_gpu(
            device.type
        )

        if isinstance(self.node, ir.TemplateBuffer):
            self.set_read_writes(
                self.node.extract_read_writes(normalize=should_normalize)
            )
        else:
            self.set_read_writes(
                dependencies.extract_read_writes(
                    self._body, *self._sizes, normalize=should_normalize
                )
            )

    def recompute_size_and_body(
        self,
        extra_indexing_constraints: Optional[tuple[dict[Any, Any], list[Any]]] = None,
        recompute_sizes_body_func: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._compute_attrs(
            extra_indexing_constraints=extra_indexing_constraints,
            recompute_sizes_body_func=recompute_sizes_body_func,
        )

    def refresh_dependencies(
        self, normalize: bool, need_clear_tiling_cache: bool
    ) -> None:
        # Fake dependencies are added manually. They can not be analyzed from
        # extract_read_writes. Find them out and apply manually.
        fake_deps: OrderedSet[Dep] = OrderedSet(
            dep for dep in self.read_writes.reads if isinstance(dep, (WeakDep, StarDep))
        )

        # don't normalize since the loop order may need to be further changed
        # later
        self.set_read_writes(
            dependencies.extract_read_writes(
                self._body, *self._sizes, normalize=normalize
            ).with_read(fake_deps)
        )

        self.pointwise_read_writes.clear_cache(self)

        if need_clear_tiling_cache:
            from .codegen.simd import SIMDScheduling

            # TODO(shunting) if this cause compilation time increase when
            # enabling LOAF by default, try just clearing the specific cache
            # entry by using a customized cache implementation rather than
            # lru_cache.
            SIMDScheduling.candidate_tilings.cache_clear()

    def apply_new_loop_order(self, new_order: Sequence[int]) -> None:
        self._body = self._body.reorder_iter_loops(
            new_order,
        )
        self._sizes = self._body.sizes

        self.refresh_dependencies(normalize=False, need_clear_tiling_cache=True)

    def merge_loops(self) -> None:
        self._body = self._body.merge_loops()
        self._sizes = self._body.sizes

        # merge_loops is called after loop reordering.
        # We still need retain fake dependencies since codegen the
        # estimated amount of memory access rely on them.
        #
        # Merge loops does not affect the tiling decision. So we
        # don't need clear the tiling cache.
        self.refresh_dependencies(normalize=True, need_clear_tiling_cache=False)

    def reorder_loops_by_dep_pair(
        self, self_dep: MemoryDep, other_dep: MemoryDep
    ) -> None:
        new_order = None
        self_sizes = self._sizes[0]
        if len(self_sizes) == self_dep.num_vars == other_dep.num_vars:
            new_order = self_dep.decide_loop_order_to_match(other_dep)

        if new_order:
            metrics.num_loop_reordering += 1
            loop_ordering_log.debug(
                "Reorder loops for %s with order %s", self.get_name(), new_order
            )
            self.apply_new_loop_order(new_order)
        else:
            loop_ordering_log.debug(
                "Don't reordering %s because we can not decide the suitable loop order",
                self.get_name(),
            )

    def debug_str_extra(self) -> str:
        name = self.get_name()
        lines = [
            f"{name}.group.device = {self.group[0]}",
            f"{name}.group.iteration = {self.group[1]}",
            f"{name}.sizes = {self._sizes}",
        ]
        for dep in self.read_writes.reads_and_writes():
            if not isinstance(dep, WeakDep):
                buf_name = dep.name
                buf = V.graph.get_buffer(buf_name)
                if not isinstance(buf, ir.TorchBindObject):
                    lines.append(f"{buf_name}_layout = {pformat(buf.layout)}")
        if isinstance(self._body, LoopBody):
            lines.append(f"class {name}_loop_body:")
            lines.append(textwrap.indent(self._body.debug_str(), "    "))

        assert self.node is not None
        lines.extend(self._debug_str_for_device())

        return "\n".join(lines)

    def get_ranges(self) -> Sequence[Sequence[sympy.Expr]]:
        return self._sizes

    def is_reduction(self) -> bool:
        assert isinstance(self.node, (ir.ComputedBuffer, ir.TemplateBuffer)), (
            f"{type(self.node)=}"
        )
        return bool(self.node.get_reduction_type())

    def is_split_scan(self) -> bool:
        assert isinstance(self.node, (ir.ComputedBuffer, ir.TemplateBuffer)), (
            f"{type(self.node)=}"
        )
        return isinstance(self.node, ir.ComputedBuffer) and isinstance(
            self.node.data, ir.SplitScan
        )

    def is_template(self) -> bool:
        return isinstance(self.node, ir.TemplateBuffer)

    def get_template_node(self) -> Optional[ir.TemplateBuffer]:
        return self.node if isinstance(self.node, ir.TemplateBuffer) else None

    def run(self, *index_vars: Sequence[sympy.Expr]) -> None:
        self.decide_inplace_update()
        self.mark_run()
        self.codegen(index_vars)

    def ranges_from_index_vars(
        self, index_vars: Sequence[Sequence[sympy.Expr]]
    ) -> dict[sympy.Expr, sympy.Expr]:
        sizes = self._sizes
        assert sum(map(len, sizes)) == sum(map(len, index_vars))
        var_ranges = dict(
            zip(
                itertools.chain.from_iterable(index_vars),
                itertools.chain.from_iterable(sizes),
            )
        )
        return var_ranges

    def codegen(self, index_vars: Sequence[Sequence[sympy.Expr]]) -> None:
        var_ranges = self.ranges_from_index_vars(index_vars)
        try:
            with (
                V.set_ops_handler(SimplifyIndexing(V.get_ops_handler(), var_ranges)),
                V.kernel.set_current_node(self),
            ):
                self._body(*index_vars)
        except Exception:
            log.fatal("Error in codegen for %s", self.node)
            raise

    def pointwise_or_reduction_read_writes(
        self, pointwise: bool = True
    ) -> dependencies.ReadWrites:
        """
        Get the memory dependencies in either the pointwise or the reduction axes.
        """
        keep_sizes, ignore_sizes = self._sizes if pointwise else reversed(self._sizes)
        return dependencies.extract_read_writes(
            self._body, keep_sizes, hidden_args=[[sympy.S.Zero] * len(ignore_sizes)]
        )

    @cache_on_self
    def pointwise_read_writes(self) -> dependencies.ReadWrites:
        """
        Get the memory dependencies in the non-reduction axes.
        """
        return self.pointwise_or_reduction_read_writes(pointwise=True)

    @cache_on_self
    def reduction_read_writes(self) -> dependencies.ReadWrites:
        """
        Get the memory dependencies in the reduction axes.
        """
        return self.pointwise_or_reduction_read_writes(pointwise=False)

    def can_inplace(self, read_dep: dependencies.Dep) -> bool:
        if self.is_template():
            return False
        if any(out.get_aliases() for out in self.get_outputs()):
            return False
        if len(self.read_writes.writes) == 1 and isinstance(
            read_dep, dependencies.MemoryDep
        ):
            write_dep = next(iter(self.read_writes.writes))
            assert isinstance(write_dep, dependencies.MemoryDep), f"{type(write_dep)=}"
            return read_dep.index == write_dep.index and read_dep.size == write_dep.size
        return False

    @cache_on_self
    def _get_atomic_add_buffers(self) -> OrderedSet[str]:
        buffers_store_as_atomic_add: OrderedSet[str] = OrderedSet()
        if isinstance(self._body, LoopBody):
            for node in self._body.get_nodes():
                if (
                    node.op == "call_method"
                    and node.target == "store"
                    and (
                        ("mode" in node.kwargs and node.kwargs["mode"] == "atomic_add")
                        or (len(node.args) == 5 and node.args[4] == "atomic_add")
                    )
                ):
                    buffers_store_as_atomic_add.add(
                        node.kwargs["name"]
                        if "name" in node.kwargs
                        else (node.args[1] if len(node.args) >= 2 else "")
                    )
        return buffers_store_as_atomic_add


def refresh_group_node_dependencies(
    group_snode: Union[FusedSchedulerNode, GroupedSchedulerNode],
) -> None:
    snodes = group_snode.snodes
    group_snode.set_read_writes(
        dependencies.ReadWrites.merge_list([x.read_writes for x in snodes])
    )

    group_snode.unmet_dependencies = (
        OrderedSet(
            dep
            for dep in OrderedSet.union(*[x.unmet_dependencies for x in snodes])
            if dep.name not in group_snode.get_buffer_names()
        )
        - group_snode.read_writes.writes
    )


def init_group_node(
    group_snode: Union[FusedSchedulerNode, GroupedSchedulerNode],
    scheduler: Scheduler,
    snodes: list[BaseSchedulerNode],
) -> None:
    assert isinstance(group_snode, (FusedSchedulerNode, GroupedSchedulerNode))
    group_snode.snodes = snodes
    group_snode.scheduler = scheduler
    group_snode.node = None
    group_snode.ancestors = OrderedSet.union(
        *[x.ancestors for x in snodes if x.ancestors is not None]
    )

    refresh_group_node_dependencies(group_snode)

    group_snode.min_order = min(x.min_order for x in group_snode.snodes)
    group_snode.max_order = max(x.max_order for x in group_snode.snodes)
    group_snode.outputs_by_name = {
        buf.get_name(): buf for buf in group_snode.get_outputs()
    }


class FusedSchedulerNode(BaseSchedulerNode):
    """
    This is a "fake" scheduler node that represents a group of scheduler nodes
    that are meant to be fused together. The way it does this is by maintaining
    its unmet dependencies as the union of its constituent nodes.
    """

    snodes: list[BaseSchedulerNode]

    @classmethod
    def fuse(
        cls, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> FusedSchedulerNode:
        assert node1.scheduler is node2.scheduler
        assert isinstance(node1, (SchedulerNode, FusedSchedulerNode))
        if node1.is_template() and isinstance(node2, ExternKernelSchedulerNode):
            # Fuse multi outputs template and its outputs
            #   * Node1 has memorydep of MultiOutput in reads
            #   * Node2 has StarDep of MultiOutput in writes
            # Rewrite the Node2' StarDep to MemoryDep, because calculate score_fusion_memory
            # of the template node and its epilogue requires the same type of dependencies
            assert isinstance(node2.node, MultiOutput)
            assert len(node2.read_writes.writes) == 1
            assert isinstance(next(iter(node2.read_writes.writes)), StarDep)
            name = next(iter(node2.read_writes.writes)).name
            template_nodes = [node for node in node1.get_nodes() if node.is_template()]
            assert len(template_nodes) == 1
            template_node = template_nodes[0]
            assert len(template_node.read_writes.writes) == 1
            write = next(iter(template_node.read_writes.writes))
            assert isinstance(write, MemoryDep)
            node2.read_writes.writes = OrderedSet(
                [
                    MemoryDep(
                        name, write.index, write.var_names, write.size, write.mode
                    ),
                ]
            )
        else:
            assert isinstance(node2, (SchedulerNode, FusedSchedulerNode))
        nodes = list(itertools.chain(node1.get_nodes(), node2.get_nodes()))
        return cls(node1.scheduler, nodes)

    @cache_on_self
    def estimate_flops(self) -> int | None:
        # don't increment counters in fused methods so we don't double count
        fps = list(
            filter(
                None,
                (
                    node.estimate_flops()
                    for node in self.get_nodes()
                    if node.is_template() or node.is_extern()
                ),
            )
        )
        if len(fps) == 0:
            return None
        ret = sum(fps)
        return ret

    def reorder_loops_by_dep_pair(
        self, self_dep: MemoryDep, other_dep: MemoryDep
    ) -> None:
        if self.is_template():
            # We can not really reorder loops for a triton template
            return
        self_sizes = None
        for snode in self.snodes:
            assert isinstance(snode, SchedulerNode)
            if self_sizes is not None and tuple(self_sizes) != tuple(snode._sizes[0]):
                loop_ordering_log.debug(
                    "Can not reorder fused node due to different sizes"
                )
                return
            self_sizes = snode._sizes[0]
        new_order = None

        assert self_sizes is not None
        if len(self_sizes) == self_dep.num_vars == other_dep.num_vars:
            new_order = self_dep.decide_loop_order_to_match(other_dep)

        if not new_order:
            loop_ordering_log.debug(
                "Dont reordering fused node %s because we can not decide the suitable loop order",
                self.get_name(),
            )
            return
        metrics.num_loop_reordering += 1
        loop_ordering_log.debug(
            "Reorder loops for fused node %s with order %s", self.get_name(), new_order
        )
        for snode in self.snodes:
            assert isinstance(snode, SchedulerNode)
            snode.apply_new_loop_order(new_order)

        refresh_group_node_dependencies(self)

    def __init__(self, scheduler: Scheduler, snodes: list[BaseSchedulerNode]) -> None:
        super().__init__(scheduler)
        init_group_node(self, scheduler, snodes)
        self.users: list[NodeUser] = []
        self.group = max(snodes, key=lambda x: int(x.is_reduction())).group

    @cache_on_self
    def get_name(self) -> str:
        return "_".join([x.get_name() for x in self.snodes])

    def get_first_name(self) -> str:
        return self.snodes[0].get_name()

    @cache_on_self
    def get_buffer_names(self) -> OrderedSet[str]:
        return OrderedSet.union(*[x.get_buffer_names() for x in self.snodes])

    def get_outputs(self) -> list[SchedulerBuffer]:
        result: list[SchedulerBuffer] = []
        for node in self.snodes:
            result.extend(node.get_outputs())
        return result

    def debug_str_extra(self) -> str:
        lines = [
            f"{self.get_name()}.snodes[{i}] =\n{node.debug_str()}"
            for i, node in enumerate(self.snodes)
        ]
        node = self.snodes[0].node
        if node is not None:
            lines.extend(self._debug_str_for_device())

        return textwrap.indent("\n".join(lines).rstrip(), "    ")

    def debug_str_short(self) -> str:
        snodes_str = [node.debug_str_short() for node in self.snodes]
        return f"{self}, snodes: {snodes_str}"

    def set_last_usage(
        self, future_used_buffers: OrderedSet[str], mutation_real_name: dict[str, str]
    ) -> None:
        # Set self.last_usage using the global information
        # This will be used for inter-kernel optimisations
        super().set_last_usage(future_used_buffers, mutation_real_name)
        # Set self.last_usage on the snodes
        # This will be used for optimisations within the kernel
        future_used_buffers: OrderedSet[str] = OrderedSet()
        for node in reversed(self.snodes):
            node.set_last_usage(future_used_buffers, mutation_real_name)
            future_used_buffers.update(node.last_usage)

    @cache_on_self
    def used_buffer_names(self) -> OrderedSet[str]:
        return OrderedSet.union(*[x.used_buffer_names() for x in self.snodes])

    @cache_on_self
    def used_or_aliased_buffer_names(self) -> OrderedSet[str]:
        return OrderedSet.union(
            *[x.used_or_aliased_buffer_names() for x in self.snodes]
        )

    def get_nodes(self) -> Sequence[BaseSchedulerNode]:
        return self.snodes

    def __repr__(self) -> str:
        return f"{type(self).__name__}(nodes={self.get_name()})"

    @cache_on_self
    def is_reduction(self) -> bool:
        return any(x.is_reduction() for x in self.snodes)

    @cache_on_self
    def is_split_scan(self) -> bool:
        return any(x.is_split_scan() for x in self.snodes)

    @cache_on_self
    def is_template(self) -> bool:
        return any(x.is_template() for x in self.snodes)

    @cache_on_self
    def get_template_node(self) -> Optional[ir.TemplateBuffer]:
        for node in self.snodes:
            if node.is_template():
                return node.get_template_node()
        return None

    def get_device(self) -> torch.device:
        return self.group[0]

    @cache_on_self
    def has_aliasing_or_mutation(self) -> bool:
        return any(x.has_aliasing_or_mutation() for x in self.snodes)

    # None of these need to be implemented, as a FusedSchedulerNode is just an
    # abstraction for scheduling purposes
    def update_mutated_names(self, renames: dict[str, str]) -> None:
        raise NotImplementedError

    def add_fake_dep(self, name: Dep) -> None:
        raise NotImplementedError

    def can_inplace(self, read_dep: dependencies.Dep) -> bool:
        raise NotImplementedError

    def debug_str(self) -> str:
        """Longer form printout for trace logs"""
        name = self.get_name()
        node_typestr = ",".join(type(n).__name__ for n in self.snodes)
        buf = IndentedBuffer()
        buf.splice(
            f"""\
{name}: {type(self).__name__}({node_typestr})
{name}.writes = {pformat(self.read_writes.writes)}
{name}.unmet_dependencies = {pformat(self.unmet_dependencies)}
{name}.met_dependencies = {pformat(self.read_writes.reads - self.unmet_dependencies)}
{name}.outputs = [
            """
        )
        with buf.indent():
            for out in self.get_outputs():
                buf.splice(out.debug_str())
        buf.writeline("]")

        try:
            buf.splice(self.debug_str_extra())
        except Exception:
            log.warning("Ignoring error in debug_str()", exc_info=True)

        return buf.getrawvalue().rstrip()


class ForeachKernelSchedulerNode(FusedSchedulerNode):
    """
    This is a schedular node that consists of a set of scheduler nodes that
    has no data dependencies among them and can be executed in parallel.
    """

    def get_consumer_subnode_for(
        self, producer: BaseSchedulerNode
    ) -> Optional[BaseSchedulerNode]:
        for buf in producer.get_outputs():
            if buf.get_name() in self.read_to_node:
                return self.read_to_node[buf.get_name()]

        return None

    def get_producer_subnode_for(
        self, consumer: BaseSchedulerNode
    ) -> Optional[BaseSchedulerNode]:
        producers = OrderedSet[BaseSchedulerNode]()
        for rd in consumer.read_writes.reads:
            if rd.name not in self.scheduler.name_to_buf:
                continue

            node_name = self.scheduler.name_to_buf[rd.name].defining_op_name()
            if node_name in self.name_to_node:
                producers.add(self.name_to_node[node_name])

        # Don't permit fusion if there are multiple subnodes
        # that this consumer reads from
        if len(producers) == 1:
            return next(iter(producers))
        else:
            return None

    @classmethod
    def can_fuse(cls, producer: BaseSchedulerNode, consumer: BaseSchedulerNode) -> bool:
        why = WhyNoFuse(producer, consumer)
        if producer.is_foreach() and consumer.is_foreach():
            producer = typing.cast(ForeachKernelSchedulerNode, producer)
            consumer = typing.cast(ForeachKernelSchedulerNode, consumer)
            foreach_match = len(producer.snodes) == len(consumer.snodes)
            if not foreach_match:
                why("foreach do not have same length")
            return foreach_match and all(
                producer.scheduler.can_fuse(l, r)
                for l, r in zip(producer.snodes, consumer.snodes)
            )
        elif consumer.is_foreach():
            if producer.is_reduction():
                why(
                    "candidate producer is a reduction, foreach ops cannot be fused with reductions currently"
                )
                return False

            consumer = typing.cast(ForeachKernelSchedulerNode, consumer)
            consumer_subnode = consumer.get_consumer_subnode_for(producer)
            if consumer_subnode is not None:
                return consumer.scheduler.can_fuse(producer, consumer_subnode)

            why("candidate producer is not dep of any foreach consumer")
            return False

        elif producer.is_foreach():
            if consumer.is_reduction():
                why(
                    "candidate consumer is a reduction, foreach ops cannot be fused with reductions currently"
                )
                return False

            producer = typing.cast(ForeachKernelSchedulerNode, producer)
            producer_subnode = producer.get_producer_subnode_for(consumer)
            if producer_subnode is not None:
                return producer.scheduler.can_fuse(producer_subnode, consumer)

            why("candidate consumer has no dep in any foreach producer")
            return False

        raise AssertionError(
            "At least one node passed to ForeachKernelSchedulerNode.can_fuse should be a foreach node"
        )

    @classmethod
    def fuse(
        cls, producer: BaseSchedulerNode, consumer: BaseSchedulerNode
    ) -> ForeachKernelSchedulerNode:
        assert producer.is_foreach() or consumer.is_foreach()
        if producer.is_foreach():
            producer = typing.cast(ForeachKernelSchedulerNode, producer)
            use_custom_partition_algo = producer.use_custom_partition_algo
            enable_autotune = producer.enable_autotune
        else:
            consumer = typing.cast(ForeachKernelSchedulerNode, consumer)
            use_custom_partition_algo = consumer.use_custom_partition_algo
            enable_autotune = consumer.enable_autotune
        prev_node_1 = None
        prev_node_2 = None
        fused_nodes: list[BaseSchedulerNode]
        if producer.is_foreach() and consumer.is_foreach():
            producer = typing.cast(ForeachKernelSchedulerNode, producer)
            consumer = typing.cast(ForeachKernelSchedulerNode, consumer)
            fused_nodes = [
                FusedSchedulerNode.fuse(l, r)
                for l, r in zip(producer.snodes, consumer.snodes)
            ]
        elif producer.is_foreach():
            producer = typing.cast(ForeachKernelSchedulerNode, producer)
            producer_subnode = producer.get_producer_subnode_for(consumer)
            fused_nodes = []
            prev_node_1 = producer
            prev_node_2 = None
            for node in producer.snodes:
                if node is producer_subnode:
                    new_node = FusedSchedulerNode.fuse(node, consumer)
                    prev_node_2 = new_node
                    fused_nodes.append(new_node)
                else:
                    fused_nodes.append(node)

        elif consumer.is_foreach():
            consumer = typing.cast(ForeachKernelSchedulerNode, consumer)
            consumer_subnode = consumer.get_consumer_subnode_for(producer)
            fused_nodes = []
            prev_node_1 = consumer
            prev_node_2 = None

            for node in consumer.snodes:
                if node is consumer_subnode:
                    new_node = FusedSchedulerNode.fuse(producer, node)
                    prev_node_2 = new_node
                    fused_nodes.append(new_node)
                else:
                    fused_nodes.append(node)
        else:
            raise AssertionError(
                "At least one node passed to ForeachKernelSchedulerNode.fuse should be a foreach node"
            )

        return cls(
            producer.scheduler,
            fused_nodes,
            use_custom_partition_algo=use_custom_partition_algo,
            prev_node_1=prev_node_1,
            prev_node_2=prev_node_2,
            enable_autotune=enable_autotune,
        )

    def __init__(
        self,
        scheduler: Scheduler,
        snodes: list[BaseSchedulerNode],
        use_custom_partition_algo: bool,
        prev_node_1: Optional[BaseSchedulerNode] = None,
        prev_node_2: Optional[BaseSchedulerNode] = None,
        enable_autotune: bool = False,
    ) -> None:
        self.read_to_node = {}
        self.name_to_node = {}

        if prev_node_1 is None or prev_node_2 is None:
            super().__init__(scheduler, snodes)

            for node in snodes:
                for read in node.read_writes.reads:
                    self.read_to_node[read.name] = node

                for name in node.get_operation_names():
                    self.name_to_node[name] = node
        else:
            self.scheduler = scheduler
            self.snodes = snodes
            self.node = None
            self.users: list[NodeUser] = []

            self.set_read_writes(
                dependencies.ReadWrites.merge_list(
                    [prev_node_1.read_writes, prev_node_2.read_writes]
                )
            )

            self.unmet_dependencies = (
                OrderedSet(
                    dep
                    for dep in OrderedSet.union(
                        prev_node_1.unmet_dependencies, prev_node_2.unmet_dependencies
                    )
                    if dep.name not in self.get_buffer_names()
                )
                - self.read_writes.writes
            )

            self.min_order = min([prev_node_1.min_order, prev_node_2.min_order])
            self.max_order = max([prev_node_1.max_order, prev_node_2.max_order])

            if prev_node_1.is_foreach():
                assert isinstance(prev_node_1, ForeachKernelSchedulerNode)
                foreach_node, other_node = prev_node_1, prev_node_2
            else:
                assert isinstance(prev_node_2, ForeachKernelSchedulerNode)
                foreach_node, other_node = prev_node_2, prev_node_1

            self.ancestors = foreach_node.ancestors
            self.ancestors.update(other_node.ancestors)

            self.name_to_node = foreach_node.name_to_node
            for name in other_node.get_operation_names():
                self.name_to_node[name] = other_node

            self.outputs_by_name: dict[str, SchedulerBuffer] = {
                k: v for snode in self.snodes for k, v in snode.outputs_by_name.items()
            }

        self.use_custom_partition_algo = use_custom_partition_algo
        device = snodes[0].get_device()
        assert device
        self.group = (device, ((sympy.Expr("combo_kernel"),),))
        self.origins = OrderedSet[torch.fx.Node]()
        self.enable_autotune = enable_autotune

    @classmethod
    def combinable_nodes(
        cls, nodes: list[BaseSchedulerNode]
    ) -> list[BaseSchedulerNode]:
        extern = [x for x in nodes if isinstance(x, ExternKernelSchedulerNode)]
        if extern:
            log.debug(
                "ComboKernels: %d external nodes are filtered %s",
                len(extern),
                [node.node.get_origins() for node in extern if node.node is not None],
            )
        filtered_nodes = [
            x
            for x in nodes
            if not isinstance(x, (NopKernelSchedulerNode, ExternKernelSchedulerNode))
        ]
        foreach_nodes = [
            x for x in filtered_nodes if isinstance(x, ForeachKernelSchedulerNode)
        ]
        if foreach_nodes:
            log.debug("ComboKernels: %d foreach nodes are filtered", len(foreach_nodes))
        filtered_nodes = [
            x for x in filtered_nodes if not isinstance(x, ForeachKernelSchedulerNode)
        ]
        template_nodes = [x for x in filtered_nodes if x.is_template()]
        if template_nodes:
            log.debug(
                "ComboKernels: %d template nodes are filtered: %s",
                len(template_nodes),
                template_nodes,
            )
        filtered_nodes = [x for x in filtered_nodes if x not in template_nodes]
        return filtered_nodes

    @staticmethod
    def _default_group_nodes_for_combo_kernels(
        scheduler: Scheduler,
    ) -> list[list[BaseSchedulerNode]]:
        """
        Returns a list of lists of nodes that are to be grouped together.
        """
        sorted_nodes = scheduler._topological_sort_nodes()
        grouped_nodes = []
        max_num_nodes = 8
        for nodes in sorted_nodes:
            grouped_nodes.extend(
                [
                    nodes[i : i + max_num_nodes]
                    for i in range(0, len(nodes), max_num_nodes)
                ]
            )

        return grouped_nodes

    group_algorithm_for_combo_kernels: Callable[
        [Scheduler], list[list[BaseSchedulerNode]]
    ] = _default_group_nodes_for_combo_kernels

    @staticmethod
    def set_group_algorithm_for_combo_kernels(
        custom_group_algorithm: Callable[[Scheduler], list[list[BaseSchedulerNode]]],
    ) -> None:
        ForeachKernelSchedulerNode.group_algorithm_for_combo_kernels = (
            custom_group_algorithm
        )

    @staticmethod
    def group_nodes_for_combo_kernels(
        scheduler: Scheduler,
    ) -> list[list[BaseSchedulerNode]]:
        return ForeachKernelSchedulerNode.group_algorithm_for_combo_kernels(scheduler)

    def mark_run(self) -> None:
        raise NotImplementedError

    def codegen(self) -> None:
        raise NotImplementedError

    def is_foreach(self) -> bool:
        return True

    def get_subkernel_nodes(self) -> list[BaseSchedulerNode]:
        """Returns a list of nodes which comprise the combo kernel.
        These nodes may be vertically fused."""
        return list(self.snodes)

    def get_nodes(self) -> Sequence[BaseSchedulerNode]:
        """Returns all nodes contained in this kernel, unpacking fused nodes
        into their constituent scheduler nodes."""
        return list(itertools.chain.from_iterable(x.get_nodes() for x in self.snodes))

    def get_first_name(self) -> str:
        return self.snodes[0].get_first_name()

    def prune_redundant_deps(
        self, name_to_fused_node: dict[str, BaseSchedulerNode]
    ) -> None:
        _prune_redundant_deps(self, name_to_fused_node, self.scheduler.name_to_buf)

        for node in self.snodes:
            node.prune_redundant_deps(name_to_fused_node)


class GroupedSchedulerNode(BaseSchedulerNode):
    """
    This is a "fake" scheduler node that represents a group of scheduler nodes
    that are meant to be *grouped* together (it does not allow another node to be scheduled
    in between its constituent nodes, nor does it allow another node to fuse into any of its constituent nodes).
    The way it does this is by maintaining its unmet dependencies as the union of its constituent nodes.
    Fusion will still happen among the nodes within each GroupedSchedulerNode.
    At codegen time, this scheduler node will be unpacked and codegen is called on each constituent node.
    """

    snodes: list[BaseSchedulerNode]

    @classmethod
    def create(cls, snodes: list[BaseSchedulerNode]) -> GroupedSchedulerNode:
        scheduler = snodes[0].scheduler
        assert all(node.scheduler is scheduler for node in snodes)
        grouped_snode = cls(scheduler, snodes)
        for snode in snodes:
            scheduler.name_to_fused_node[snode.get_name()] = grouped_snode
        scheduler.name_to_fused_node[grouped_snode.get_name()] = grouped_snode
        return grouped_snode

    def __init__(self, scheduler: Scheduler, snodes: list[BaseSchedulerNode]) -> None:
        super().__init__(scheduler)
        init_group_node(self, scheduler, snodes)

    def unpack(self) -> list[BaseSchedulerNode]:
        """
        Do fusion among nodes within this GroupedSchedulerNode,
        and then unpack this GroupedSchedulerNode into regular nodes.
        """
        for snode in self.snodes:
            self.scheduler.name_to_fused_node[snode.get_name()] = snode
        del self.scheduler.name_to_fused_node[self.get_name()]
        return self.scheduler.fuse_nodes(self.snodes)

    def add_fake_dep(self, fake_dep: Dep) -> None:
        self.set_read_writes(self.read_writes.with_read(fake_dep))
        self.unmet_dependencies.add(fake_dep)

    @cache_on_self
    def get_name(self) -> str:
        return "_".join([x.get_name() for x in self.snodes])

    def get_first_name(self) -> str:
        return self.snodes[0].get_name()

    @cache_on_self
    def get_buffer_names(self) -> OrderedSet[str]:
        return OrderedSet.union(*[x.get_buffer_names() for x in self.snodes])

    def get_outputs(self) -> list[SchedulerBuffer]:
        result: list[SchedulerBuffer] = []
        for node in self.snodes:
            result.extend(node.get_outputs())
        return result

    @cache_on_self
    def estimate_flops(self) -> int | None:
        # don't increment counters in fused methods so we don't double count
        fps = list(
            filter(
                None,
                (
                    node.estimate_flops()
                    for node in self.get_nodes()
                    if node.is_template() or node.is_extern()
                ),
            )
        )
        if len(fps) == 0:
            return None
        ret = sum(fps)
        return ret

    def get_nodes(self) -> Sequence[BaseSchedulerNode]:
        return self.snodes

    @classmethod
    def can_fuse(cls, producer: BaseSchedulerNode, consumer: BaseSchedulerNode) -> bool:
        # GroupedSchedulerNode cannot be fused with another node
        return False


def pick_loop_order(
    stride_lengths: list[list[int]],
    sizes: Sequence[sympy.Expr],
    priority_idx: tuple[int, ...] = (),
) -> list[int]:
    """
    A heuristic to decide loop iteration orders.  This has not been well
    tuned and may be something we should autotune.
    """

    @functools.cmp_to_key
    def index_cmp(a: int, b: int) -> int:
        if sizes[a] == 1 or sizes[b] == 1:
            # 1-sizes don't matter, just move them to the end
            return cmp(sizes[a] == 1, sizes[b] == 1)

        # Take abs, otherwise flipped dimensions are treated as smaller
        # strides than contiguous dims
        stride_len_a = [abs(sl[a]) for sl in stride_lengths]
        stride_len_b = [abs(sl[b]) for sl in stride_lengths]

        # equivalent to
        # np.logical_or(stride_lengths[:, b] == 0, stride_lengths[:, a] < stride_lengths[:, b]).all()
        a_first = sum(
            sl_b == 0 or sl_a < sl_b for sl_a, sl_b in zip(stride_len_a, stride_len_b)
        )
        b_first = sum(
            sl_a == 0 or sl_b < sl_a for sl_a, sl_b in zip(stride_len_a, stride_len_b)
        )
        if a_first > b_first:
            return -1
        if b_first > a_first:
            return 1

        # otherwise contiguous
        return cmp(b, a)

    order = list(reversed(range(len(stride_lengths[0]))))
    if len(priority_idx) > 0:
        # if we have priority node, only use that node's order
        stride_lengths = [stride_lengths[pi] for pi in priority_idx]
    if config.pick_loop_orders:
        order.sort(key=index_cmp)
    return order


@dataclasses.dataclass
class NodeUser:
    node: Union[BaseSchedulerNode, OutputNode]
    can_inplace: bool = False

    # A weak user must be scheduled after a given node, but doesn't actually
    # use the result
    is_weak: bool = False

    def __hash__(self) -> int:
        return hash((self.node.get_name(), self.can_inplace, self.is_weak))

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, NodeUser)
            and self.get_name() == other.get_name()
            and self.can_inplace == other.can_inplace
            and self.is_weak == other.is_weak
        )

    def get_name(self) -> str:
        return self.node.get_name()

    def merge(self, other: NodeUser) -> NodeUser:
        assert self.node is other.node
        return NodeUser(
            self.node,
            self.can_inplace and other.can_inplace,
            self.is_weak and other.is_weak,
        )


_post_grad_graph_counter = itertools.count()

import re
import math
from itertools import product
from collections import defaultdict
import sympy

class DependencyTracker:
    """
    inner_fn 문자열을 파싱하여, 각 변수(tmpN)가 
    어떤 기본 인덱스(i0~i3)에 의존하는지 추적만 수행
    """
    
    def __init__(self):
        self.base_indices = {'i0', 'i1', 'i2', 'i3'}
        
        # 맵 1: 변수 -> 기본 인덱스 의존성 (예: {'tmp0': {'i1'}})
        self.var_deps = {idx: {idx} for idx in self.base_indices}
        
        # 맵 2: ModularIndexing 추적을 위함
        self.var_transform_info = {}
        
        # 맵 3: 버퍼 로드 -> 기본 인덱스 의존성
        self.load_deps = defaultdict(set)
        
        # 맵 4: 버퍼 로드 -> 변환 정보
        self.load_transform_info = defaultdict(list)
        
        # [수정] 맵 5: '수학 tmp 변수'의 해석된 표현식
        # 예: {'tmp1': 'r0_0 + 3072 * tmp0'}
        self.var_expr_str = {}
        
        # [신규] 맵 6: 'ops.load'로 정의된 '값 변수' 집합
        # 예: {'tmp0'}
        self.value_load_vars = set()
        
        # [수정] 맵 7: 버퍼 로드의 '최종 해석된' 인덱스 문자열
        # 예: {'arg1_1': 'r0_0 + 3072 * tmp0', 'arg0_1': 'i1'}
        self.load_index_expr_str = {}
        
        # 정규식
        self.RE_ASSIGN = re.compile(r'^\s*(\w+)\s*=\s*(.*)$')
        self.RE_LOAD = re.compile(r'ops\.load\((\w+),\s*(.*)\)$')
        self.RE_VARS = re.compile(r'\b(\w+)\b')
        self.RE_MODULAR = re.compile(r'ModularIndexing\((\w+),\s*(\d+),\s*(\d+)\)')

    def _get_deps_from_expr(self, expr_str: str) -> set[str]:
        # ... (기존과 동일) ...
        deps = set()
        used_vars = self.RE_VARS.findall(expr_str)
        for var in used_vars:
            if var in self.var_deps:
                deps.update(self.var_deps[var])
        return deps
        
    def process_function(self, inner_fn_str: str):
        """inner_fn 전체를 한 줄씩 파싱"""
        self.var_deps = {idx: {idx} for idx in self.base_indices}
        self.var_transform_info = {}
        self.load_deps = defaultdict(set)
        self.load_transform_info = {}
        
        lines = inner_fn_str.split('\n')
        for line in lines:
            line = line.strip()
            match = self.RE_ASSIGN.match(line)
            if not match:
                continue
                
            target_var = match.group(1)
            expr_str = match.group(2)
            
            # 기본 인덱스 의존성 추적
            current_deps = self._get_deps_from_expr(expr_str)
            self.var_deps[target_var] = current_deps
            
            # Modularindexing을 위한 추적
            mod_match = self.RE_MODULAR.search(expr_str)
            current_transform_info = None
            
            if mod_match:
                # 예: tmp10 = ModularIndexing(i1, 4, 8)
                source_var = mod_match.group(1) # 'i1'
                info = {
                    "source": "ModularIndexing",
                    "axis_deps": self.var_deps.get(source_var, set()), # {'i1'}
                    "param": (int(mod_match.group(2)), int(mod_match.group(3)))
                }
                self.var_transform_info[target_var] = info
                current_transform_info = info
            
            else:
                # 변환 정보 전파
                used_vars = self.RE_VARS.findall(expr_str)
                for var in used_vars:
                    if var in self.var_transform_info:
                        propagated_info = self.var_transform_info[var]
                        self.var_transform_info[target_var] = propagated_info
                        current_transform_info = propagated_info
                        break # (간단한 전파: 첫 번째 정보만 가져옴)
                        
            if current_transform_info:
                self.var_transform_info[target_var] = current_transform_info            
            
            # 로드 정보 수집
            load_match = self.RE_LOAD.search(expr_str)
            if load_match:
                buf_name = load_match.group(1)
                index_var_with_paren = load_match.group(2)
                
                # 'index_var_str'에서 마지막 ')'를 제거.
                if index_var_with_paren.endswith(')'):
                    index_var_str = index_var_with_paren[:-1].strip()
                else:
                    index_var_str = index_var_with_paren # (예외 처리)
                
                # 실제로 사용하는 index를 찾아내기 위함
                index_deps = self._get_deps_from_expr(index_var_str)
                self.load_deps[buf_name].update(index_deps)
                
                # 만약 index 정보에 tmp가 있으면 tmp가 포함된 모든 변수를 확인
                # used_vars_in_index = self.RE_VARS.findall(index_var)
                if current_transform_info:
                    self.load_transform_info[buf_name] = current_transform_info
                self.load_index_expr_str[buf_name] = index_var_str
                
    def get_load_dependencies(self, buf_name):
        return self.load_deps.get(buf_name, set())

    def get_load_transform_info(self, buf_name):
        """조회: 이 버퍼 로드에 엮인 '변환 정보' 반환(ModularIndexing)"""
        return self.load_transform_info.get(buf_name, None)

    def get_load_index_expr(self, buf_name):
        return self.load_index_expr_str.get(buf_name, None)
    
class Scheduler:
    """
    A Scheduler is a graph of BaseSchedulerNodes. It is responsible for
    optimizations such as fusion, reorder, and graph partition.
    """

    __dep_size_hint_cache: dict[Dep, int]

    def __init__(self, nodes: list[ir.Operation]) -> None:
        with dynamo_timed("Scheduler.__init__"):
            self._init(nodes)

    def _init(self, nodes: list[ir.Operation]) -> None:
        super().__init__()
        self.__dep_size_hint_cache = {}
        V.graph.scheduler = self
        self.backends: dict[torch.device, BaseScheduling] = {}
        self.post_grad_graph_id = next(_post_grad_graph_counter)
        self._graph_partition_counter = itertools.count()

        self.completed_operations: OrderedSet[str] = OrderedSet()
        self.available_buffer_names = OrderedSet(
            [
                *V.graph.graph_inputs.keys(),
                *V.graph.constants.keys(),
                *V.graph.torchbind_constants.keys(),
            ]
        )
        # youngsu define
        self.tile_info = []
        
        self.fusion_map_cache = {}
        
        self.nodes = [self.create_scheduler_node(n) for n in nodes]
        self.update_zero_dim_cpu_tensor()
        # some new constants could have been created above
        self.available_buffer_names.update(V.graph.constants.keys())
        for node in self.nodes:
            node.prune_deps()

        self.name_to_donated_buffer: dict[str, SchedulerDonatedBuffer] = (
            self.get_donated_buffers()
        )
        self.name_to_node: dict[str, BaseSchedulerNode] = {
            n.get_name(): n for n in self.nodes
        }
        self.name_to_buf: dict[str, SchedulerBuffer] = {
            buf.get_name(): buf for node in self.nodes for buf in node.get_outputs()
        }
        self.name_to_fused_node: dict[str, BaseSchedulerNode] = self.name_to_node.copy()

        self.name_to_fused_node2: dict[str, BaseSchedulerNode] = self.name_to_node.copy()
        
        self.name_to_fused_node3: dict[str, BaseSchedulerNode] = self.name_to_node.copy()
        
        self.all_fusions = []
        
        #youngsu define
        self.tracker = DependencyTracker()
        # stride 조회를 위함
        self.graph_buffers_map = {buf.name: buf for buf in V.graph.buffers}
        self.graph_input_args_map = {arg_name: value for arg_name, value in V.graph.graph_inputs_original.items()}
        # fusion된 pair들을 저장하기 위함. [[(op0, op1), (op0, op2), ..], [(op4, op5), (op5, op6), ..]]
        self.fusion_group = {}
        # mutation_real_name: Maps back to the original name for codegen
        # Example:
        # If you mutate buf0 inside of buf1's kernel, then:
        # mutation_real_name = {"buf0" : "buf1"}
        # all subsequent uses of buf0 become buf1's usage in dependency graph
        self.mutation_real_name: dict[str, str] = {}

        # We handle mutation by renaming modified versions of the same
        # buffer in the dependency graph to prevent cycles.
        # mutation_renames: tracks the current name for a given buffer
        #                   (changed once per mutation)
        # Example:
        # If you mutate buf0 inside of buf1's kernel, then:
        # mutation_renames = {"buf1" : "buf0"}
        # in codegen we only use buf0, never buf1
        self.mutation_renames: dict[str, str] = {}

        # Must run first to correctly set dependencies, before all other passes that rely on
        # reading from .read_writes.reads or .unmet_dependencies
        self.nodes = comms.decide_global_ordering_of_comms(
            self.nodes,
            self.name_to_buf,
            self.name_to_fused_node,
        )

        self.compute_dependencies()
        self.nodes = self.topological_sort_schedule(self.nodes)
        self.dead_node_elimination()
        self.name_to_fused_node = {n.get_name(): n for n in self.nodes}
        self.compute_ancestors()

        metrics.ir_nodes_pre_fusion += len(self.nodes)
        from torch._inductor.debug import log_ir_post_fusion, log_ir_pre_fusion

        log_ir_pre_fusion(self.nodes)
        self.num_orig_nodes = len(self.nodes)
        self.create_foreach_nodes()
        self.nodes = self.topological_sort_schedule(self.nodes)
        self.logged_slow_fusion = OrderedSet[tuple[str, str]]()
        if config._pre_fusion_custom_pass is not None:
            self.nodes = config._pre_fusion_custom_pass(self.nodes)
        
        self.tile_based_results = self.nodes
        ########################################################################
        
        self.get_buffer_info()
        # fusedResult, fusion_groups = self.get_input_output_tile()
        
        # 각 node별 tile information을 저장해서 넘겨준다.
        flatten_tile  = self.get_input_output_tile()
        
        ########################################################################
        self.for_fusion_group = OrderedSet(self.nodes)
        
        traffic_cost0 = self.calculate_traffic_after_fusion(self.nodes)
        cost0 = self.calculate_traffic_breakdown(self.nodes)
        final_cost0 = self.calculate_traffic_breakdown_strict_fixed(self.nodes)
        #tile info 다시 저장(지금 너무 복잡하게 이중으로 저장되어있음 op0[op0[0]]이런식으로) => op0[0]으로 data structure 변형
        for i in self.nodes:
            if not isinstance(i, ExternKernelSchedulerNode):
                i.tile_info = i.tile_info[i.get_name()]
        
        tile_based_result = self.fuse_nodes2(self.nodes)
        # self.nodes = tile_based_result
        
        print("++++++++++", tile_based_result, len(tile_based_result))
        #########################################################################
        #이제 원래 PyTorch pass로 따라갈 수 있도록
        config.turn_on_my_fusion_pass = False
        # config.skip_speedup_by_fusion = False
        
        
        print("before fusion process :", len(self.nodes))
        self.nodes = self.fuse_nodes(self.nodes)
        print("---------------------------------------")
        print("=========", self.nodes, len(self.nodes))
        
        # welder_like_result : source node부터 인접 노드와의 fusion
        # tile_based_result : reused tile shape을 통해서 fusion pair를 score 순서로 fusion한 결과
        # self.nodes : 기존 PyTorch에서의 fusion 결과
        # 해당 3가지의 fusion 결과에서 FusedSchedulerNode를 통해서 해당 결과가 얼마나 data reuse를 잘 했는가? 메모리 절약을 잘했는가를 비교해보자.
        # score_fusion_memory를 확인해보면 common_memory_dep를 통해서 공통된 dependencies의 buffer size를 연산해서 메모리 절약 정도를 연산한다.
        # 1. 각각의 nodes에서 FusedSchedulerNode만을 방문해서 메모리 절약 정도를 합산
        
        # sum1 = self.saved_memory_score_for_fusionGroup(welder_like_result)
        sum2 = self.saved_memory_score_for_fusionGroup(tile_based_result)
        sum3 = self.saved_memory_score_for_fusionGroup(self.nodes)
        
        # print("****welder_like**********tile_based************PyTorch****", sum1, sum2, sum3)
        
        # traffic_cost1 = self.calculate_traffic_after_fusion(welder_like_result)
        # traffic_cost2 = self.calculate_traffic_after_fusion(tile_based_result)
        # traffic_cost3 = self.calculate_traffic_after_fusion(self.nodes)
        
        # print("-----origin vs welder-like vs tile-based vs PyTorch fusion----------------------------------", traffic_cost0, traffic_cost2, traffic_cost3)
        
        # cost1 = self.calculate_traffic_breakdown(tile_based_result)
        cost2 = self.calculate_traffic_breakdown(self.nodes)
        
        # final_cost1 = self.calculate_traffic_breakdown_strict_fixed(tile_based_result)
        final_cost2 = self.calculate_traffic_breakdown_strict_fixed(self.nodes)
                
        # print("-----origin vs welder-like vs tile-based vs PyTorch fusion----------------------------------", cost0, cost1, cost2)
        
        # print("----final -origin vs welder-like vs tile-based vs PyTorch fusion----------------------------------", final_cost0, final_cost1, final_cost2)
        
        
        
        ########################################################################
        if config._post_fusion_custom_pass is not None:
            self.nodes = config._post_fusion_custom_pass(self.nodes)
        self.merge_loops()
        self.finalize_multi_template_buffers()
        if config.combo_kernels:
            self.create_combo_kernel_nodes(num_ck_nodes=None)

        # Peak memory pass and overlap pass must run last, otherwise
        # other reordering passes could undo their effects.
        if config.reorder_for_peak_memory:
            from .memory import reorder_for_peak_memory

            self.nodes = reorder_for_peak_memory(
                self.nodes,
                self.name_to_buf,
                self.name_to_fused_node,
                OrderedSet(V.graph.graph_inputs.keys()),
                OrderedSet(V.graph.get_output_names()),
            )
        if config.reorder_for_compute_comm_overlap:
            self.nodes = comms.reorder_compute_and_comm_for_overlap(self.nodes)
        self.process_grouped_nodes()

        if torch._inductor.config.graph_partition:
            self.nodes = self.maybe_reorder_for_minimizing_partition(self.nodes)
            self.nodes = self.reorder_for_partition_with_simple_dependency(self.nodes)

        self.compute_last_usage()
        log_ir_post_fusion(self.nodes)
        V.debug.graph_diagram(self.nodes)
        self.debug_draw_graph()

        # used during codegen:
        self.buffer_names_to_free: OrderedSet[str] = OrderedSet()

        # fx graph node to the position it appears in the graph
        # for debug attribution
        self.origin_to_index: dict[torch.fx.Node, int] = {}

        get_metric_table("graph_stats").add_row(
            lambda: {
                "graph_id": self.post_grad_graph_id,
                "num_nodes_before_fusion": self.num_orig_nodes,
                "num_nodes_after_fusion": len(self.nodes),
            }
        )
#####################################################################################

    def horizontal_fusion(self, fusedResult):
        fusedResult = OrderedSet(fusedResult)
        final_fusion_group = []
        # 기존에 만들어진 fusedResult에서 SchedulerNode를 대상으로 horizontal fusion이 가능한 node만을
        # fusion 한다.
        # 같은 buffer name을 쓰는 node를 먼저 반환해서 순회하면서 FusedSchedulerNode에 있는 node라면
        # continue하고 만약 없다면 하나의 node로 합칠 수 있는지 확인해서 합치는 방식 사용
        horizontal_fusion = []
        buffer_names_grouping = collections.defaultdict(list)
        for node in self.nodes:
            if self.unfusable_node(node):
                continue
            for buf in node.used_buffer_names():
                buffer_names_grouping[buf].append(node)
        
        only_schedulerNode = []
        for node in fusedResult:
            if isinstance(node, SchedulerNode) and not isinstance(node.node, ir.MultiTemplateBuffer):
                only_schedulerNode.append(node)
        
        for node_grouping in buffer_names_grouping.values():
            result = self.check_horizontal_fusion(node_grouping, only_schedulerNode)
            # result의 결과가 있는 경우에만 append
            if result:
                horizontal_fusion.append(result)
        
        sorted_groups = sorted(horizontal_fusion, key=len, reverse= True)
        
        # 만약 horizontal_fusion에 겹치는 요소가 있으면 더 큰 fusion을 하는 group을 놔두고 나머지는 제거
        horizontal_groups = []
        seen_nodes = set()
        for group in sorted_groups:
            has_overlap = any(node in seen_nodes for node in group)
            if not has_overlap:
                horizontal_groups.append(group)
                for node in group:
                    seen_nodes.add(node)
                   
        for group in horizontal_groups:
            # 가장 첫번째 노드를 초기화해놓는다.
            for node2 in group:
                node1 = self.name_to_fused_node2[group[0].get_first_name()]
                
                if node2 == node1:
                    continue
                else:
                    device = node1.get_device()
                    node3 = self.get_backend(device).fuse(node1, node2)
                    fusedResult.remove(node1)
                    fusedResult.remove(node2)
                    fusedResult.add(node3)
                    self.name_to_fused_node2.update(
                        {n.get_name(): node3 for n in node3.get_nodes()}
                    )
        fusedResult = sorted(fusedResult, key=lambda x: x.min_order)
        fusedResult = self.topological_sort_schedule(fusedResult)        
        self.prune_redundant_deps(fusedResult)        
        
        return fusedResult
            
    def check_horizontal_fusion(self, node_grouping, only_schedulerNode):
        final_horizontal_fusions = []
        
        seen = set()
        
        for node1_index, node1 in enumerate(node_grouping):
            horizontal_fusion = []
            for node2 in node_grouping[node1_index + 1 : node1_index + 1 + config.max_fusion_buffer_group_pairwise_attempts]:
                key = (node1, node2)
                if key in seen:
                    continue
                seen.add(key)
                
                if node1 in only_schedulerNode and node2 in only_schedulerNode:
                    
                    if not self.are_long_distant_nodes(node1, node2) and not self.will_fusion_create_cycle(node1, node2):
                        horizontal_fusion.append([node1, node2])
            if not horizontal_fusion:
                continue
            else:
                # 먼저 가장 앞의 node1은 append한다.
                final_horizontal_fusions.append(node1)
            for node in horizontal_fusion:
                # 그리고 다음 node2로 append된 모든 node를 저장한다.
                final_horizontal_fusions.append(node[-1])
           
            break
        
        return final_horizontal_fusions
        
        
    def get_buffer_info(self):
        for node in self.nodes:
            if isinstance(node, (SchedulerNode, FusedSchedulerNode)): 
                print(node.get_name())
                if not isinstance(node.node, ir.MultiTemplateBuffer) and not isinstance(node.node, ir.CppTemplateBuffer):
                    print(node.node.data)
                print(node.node.layout)
                print("reads : ", node.read_writes.reads)
                print("writes : ", node.read_writes.writes)
                print("\n")
            else:
                print(node.get_name(), end='\n')
                print(node)
                print("reads : ", node.read_writes.reads)
                print("writes : ", node.read_writes.writes)
                print("\n")
        print("==================================================================================")
        
    #use tile_map to mapping output tile and input tile    
    def get_input_output_tile(self):
        tile_map = []
        for node in self.nodes:
            #일단 mm연산에 대해서는 skip(MultiTemplateBuffer)
            if isinstance(node, (SchedulerNode, FusedSchedulerNode)) and not isinstance(node.node, ir.MultiTemplateBuffer) and not isinstance(node.node, ir.CppTemplateBuffer):
                is_reduction = node.is_reduction()
                if is_reduction:
                    # reduction_ranges[0] -> reduction_ranges
                    tile_map.append(self.build_op_entry2(node.get_name(), node.node.layout, node.read_writes.reads, node.read_writes.writes, node.node.data.reduction_ranges, is_reduction, str(node.node.data), node))
                    
                else:
                    tile_map.append(self.build_op_entry2(node.get_name(), node.node.layout, node.read_writes.reads, node.read_writes.writes, None, is_reduction, str(node.node.data), node))
            # MultitemplateBuffer에 대해서도 epilogue fusion이 가능할 수 있도록 write dependencies만 뽑아서 비교하는 형식
            # 일단 mm 연산에 대해서는 write buffer 정보만을 가지고 수행(epilogue fusion)
            elif isinstance(node.node, ir.MultiTemplateBuffer):
                tile_map.append(self.build_op_entry2(node.get_name(), node.node.layout, node.read_writes.reads, node.read_writes.writes, None, None, None, node))
            
                   
        flatten_tile = self.group_by_node(tile_map)
        # print(flatten_tile)
        # fusedNodes, fusion_group = self.group_op(flatten_tile)
        # fusedResult, fusion_groups = self.group_op(flatten_tile)
        
        # print(fusedResult)
        # print(fusion_groups)
        # print("length of fusion_group",len(fusion_group))
        # print(fusion_groups)
        # print(fusedNodes)
        # return fusedNodes, flatten_tile, fusion_group
        # return fusedResult, fusion_groups
        return flatten_tile
        
    
    #to generate all candidate sizes of each axis
    def candidate_sizes_for_axis(self, n):
        if n == 1 : return [1]
        factors = set()
        sqrt_n = int(n**0.5)
        
        for i in range(1, sqrt_n+1):
            if n % i ==0:
                factors.add(i)
                factors.add(n // i)
        
        #add exponential of 2(<n)
        p = 1
        while p < n and p <= 32:
            factors.add(p)
            p <<= 1
            
        # two_powers = [2, 4, 8, 16, 32]
        final_factors = [s for s in sorted(list(factors))]
        return final_factors
    
    #generate all output tile config
    def gen_output_tile_config(self, output_layout, write_deps):
        per_axis_candidate =[]
        i = 0
        # output tile dimension을 하나씩 순회하면서 각각의 후보군 정함
        for output in output_layout:
            cands = self.candidate_sizes_for_axis(output)
            per_axis_candidate.append((i, cands))
            i+=1
        tiles = []
        # 각 후보군을 모두 조합한 결과를 tiles에 저장 후 반환
        for sizes in product(*[c for _, c in per_axis_candidate]):
            grid_size = self.calculate_grid_size(sizes, output_layout)
            tiles.append({'output_tile': write_deps.__getstate__()[0].name, 'candidates' : list(sizes), 'grid_size' : grid_size})
        return tiles
    
    def propagation_input_tile(self, output_tile, write_buffer_name, read_deps, reduction_ranges, is_reduction, tracker : 'DependencyTracker', buffers_map, input_arg_map):
        
        # 최종 input tile shape을 담을 딕셔너리 초기화
        input_tile_map = {}
        reduction_list = []
        # '논리적 인덱스' -> '타일 크기' 맵
        spatial_tile_map = {f'i{i}': output_tile[i] for i in range(len(output_tile))}
        
        if(write_buffer_name == "buf6"):
            print("making op6 input tile")
        
        reduction_tile_map = {}
        if is_reduction:
            reduction_index_names = {f'r{i}_0' for i in range(len(reduction_ranges))}
            # reduction index가 있는 곳을 reduction_range로 고정
            reduction_tile_map = {f'r{i}_0': reduction_ranges[i] for i in range(len(reduction_ranges))}
        
        logical_tile_map = {**spatial_tile_map, **reduction_tile_map}
        
        # Affine Heuristic 파싱용 정규식
        RE_TERM_PARSER = re.compile(r'^\s*(\d+)\s*\*\s*(.+)\s*$|^\s*(.+)\s*$')
        RE_VAR_LIKE = re.compile(r'\b(i[0-3]|r\d+_\d+|tmp\d+)\b')
        
        
        for read in read_deps.__getstate__():
            input_name = read.name
            
            # 원본 레이아웃을 가져오기
            layout_obj = buffers_map.get(input_name, None) or input_arg_map.get(input_name, None)
            layout = layout_obj.layout
            origin_shape = layout.size
            origin_strides = layout.stride
            origin_dim = len(origin_shape)
            
            # input tile을 layout을 기준으로 dimension을 정하도록 함.
            current_input_tile = [1] * origin_dim
            
            if not origin_strides: 
                input_tile_map[input_name] = current_input_tile
                continue
            
            # 현재 어떤 축이 어떤 stride를 가졌는지 mapping
            stride_to_axis_map = {s: i for i, s in enumerate(origin_strides) if s > 0}
            
            # 나중에 계수 비교가 불가능할 때 reshape, permute과 같은 것을 Aten IR을 통해서 분석하기 위해 사용
            # 'producer_node' 획득 (Fallback용)
            producer_node = layout_obj.origin_node
            if producer_node is None and layout_obj.origins:
                 producer_node = list(layout_obj.origins)[0]
            
            # ---  [시도 1: Affine Heuristic] ---
            index_expr_str = tracker.get_load_index_expr(input_name)
            physical_axis_contributions = defaultdict(int)
            affine_success = (index_expr_str is not None)
            
            current_input_uses_reduction = False
            
            if affine_success:
                terms = re.split(r'\s*\+\s*', index_expr_str)
                
                for term in terms:
                    term = term.strip()
                    if not term: 
                        continue
                    match = RE_TERM_PARSER.match(term)
                    if not match: 
                        continue
    
                    coeff_str, var_str_1, var_str_2 = match.groups()
                
                    # (3a. 계수/변수 분리)
                    if coeff_str: 
                        var_str, coeff = var_str_1, int(coeff_str)
                    else: 
                        var_str, coeff = var_str_2, 1

                    # 상수항 무시
                    if not var_str or var_str.isdigit(): 
                        continue
                    
                    # 만약 계수가 stride안에 없으면 해당 tile은 reshape, transpose와 같은 연산이 발생했다고 가정하고 계수 비교를 하지 않고 Aten IR을 확인
                    if coeff not in stride_to_axis_map:
                        affine_success = False
                        break
                    
                    phys_axis = stride_to_axis_map[coeff]
                    
                    # (3c. 논리적 인덱스 찾기)
                    # [수정] RE_VAR_LIKE를 var_str에 직접 사용
                    idx_match = RE_VAR_LIKE.search(var_str)
                    logical_index = None
                    if idx_match: 
                        logical_index = idx_match.group(1) # 'i1', 'r0_0', 'tmp0'
                    else:
                        # 'ModularIndexing(i3...)' 같은 복합 구문 처리(만약 if문에서 처리 못하면)
                        tmp_deps = tracker._get_deps_from_expr(var_str)
                        if tmp_deps: 
                            logical_index = list(tmp_deps)[0] # 'i3'
                    if not logical_index: continue
                    
                    # tmp같이 indirect path가 있으면 tmp를 역추적해서 어떤 index를 가리키는지 확인
                    if logical_index.startswith('tmp'):
                        underlying_deps = tracker.var_deps.get(logical_index, set())
                        if not underlying_deps:
                            affine_success = False # [실패] 간접 접근 (예: op0의 *tmp0)
                            break
                        logical_index = list(underlying_deps)[0]
                    
                    if is_reduction and logical_index in reduction_index_names:
                        current_input_uses_reduction = True
                    
                    if logical_index not in logical_tile_map:
                        continue
                    
                    # logical_index는 output tile shape을 그대로 따라가게 함.
                    tile_val = logical_tile_map[logical_index]
                    
                    # ModularIndexing 연산이 있을 때만 수행
                    transform_info = tracker.get_load_transform_info(input_name)
                    if transform_info:
                        if transform_info["source"] == 'ModularIndexing' and logical_index in transform_info['axis_deps']:
                            
                            divisor = transform_info['param'][0]
                            modulus = transform_info['param'][1]
                            if divisor == 1:
                            # ModularIndexing(i3, 1, 64)이면 i3는 0 - 63 범위에서 반복적으로 index를 접근한다. 따라서 min(x, 64)를 통해서 64보다 항상 작은 수가 나오도록 해야 한다.
                                tile_val = min(tile_val, modulus)
                            # 그런데 start index를 알 수 없으니 항상 start index를 0이라고 가정한다. (start index가 어디냐에 따라 필요한 input tile의 크기가 달라짐)
                            # 아직 start index를 어떻게 정의해야하는지 모름(현재는 과추정되고 있음)
                            else:
                                tile_val = tile_val//divisor
                                
                    
                    physical_axis_contributions[phys_axis] += tile_val
            
            # pointwise에서 뭔가 reshape, transpose와 같은게 발생하면 많이 생기는 듯
            # 만약 위의 계수 비교가 실패한 경우 Aten IR을 비교
            if not affine_success:
                current_input_uses_reduction = False
                # input가 사용하는 index를 가져오기
                used_indices = tracker.get_load_dependencies(input_name)
                # 로드에 엮인 modular 정보 가져오기
                mod_info = tracker.get_load_transform_info(input_name)
            
                if is_reduction:
                    used_output_indices = used_indices - reduction_index_names
                    used_reduction_indices = used_indices & reduction_index_names
                    if used_reduction_indices:
                        current_input_uses_reduction = True

                else:
                    used_output_indices = used_indices
                    used_reduction_indices = set()  
                
                logical_tile = []            

                # 출력의 각 축 전파
                # 이부분은 그저 output tile shape에 대해서 어떤 tile shape을 원한다는 것을 의미하는 것이지 실제 layout을 통해서 어떤 tile shape이 정확하게 요구된다는 것을 의미하지는 않는다.
                # 정확하게 어떤 input tile shape이 요구되는지를 알기 위해서는 V.graph내부의 GraphLowering 객체의 정보를 이용한다.
                for i in range(len(output_tile)):
                    index_name = f'i{i}'
                    if index_name in used_output_indices:
                        if mod_info and index_name in mod_info['axis_deps']:
                            if mod_info["source"] == 'ModularIndexing':
                                # ModularIndexing에서 연속적으로 가져오는 축을 정하기 위함(연속되는 축 min값으로 두고 output tile과 비교)
                                input_axis_size = mod_info['param'][1]
                                logical_tile.append(min(output_tile[i], input_axis_size))
                        else:
                            # 그 외의 tile shape은 output tile shape 그대로 따라감.
                            logical_tile.append(output_tile[i])

                    else:
                        # 만약 사용하는 index가 아니면 broadcast로 보고 해당 축은 1로 broadcasting
                        logical_tile.append(1)

            
                # 실제로 layout 변화가 있었는지 확인하는 곳(위에서 구한 논리 타일이 실제 layout과 정확하게 mapping이 될 수 있도록 Aten IR을 분석함.)
                layout_map = self._find_layout_map(input_name, write_buffer_name)
                
                # 마지막으로 logical_tile을 실제 요구되는 tile로 정확하게 mapping 될 수 있도록 바꿔야 함.
                final_logical_requirement = self._apply_inverse_layout_map(
                    logical_tile,
                    layout_map,
                    origin_shape,
                    producer_node
                )
                current_input_tile = final_logical_requirement
                
            else:
                # --- 5. [Affine 성공] ---
                # 'physical_axis_contributions'를 기반으로 '물리적 타일' 생성
                for phys_axis, tile_val in physical_axis_contributions.items():
                    current_input_tile[phys_axis] = tile_val
            
            # 실제 입력 layout을 보고 shape을 넘을 수 없도록 크기를 제한해 둠. 이렇게 하면 padding 같은 연산이 있을 때 딱 필요한 만큼만을 가져올 수 있음.
            for dim_idx, (req_size, phy_size) in enumerate(zip(current_input_tile,origin_shape)):
                current_input_tile[dim_idx] = min(req_size, phy_size)
            
            
            if current_input_uses_reduction and input_name not in reduction_list:
                reduction_list.append(input_name)
                
            input_tile_map[input_name] = current_input_tile
        
        return input_tile_map, reduction_list
    
    def _apply_inverse_layout_map(sef, consumer_logical_tile, layout_map, original_shape, producer_node):
        """
        레이아웃 맵' (fx.Node 리스트)을 '소비자 -> 생산자' 순서로 순회하며,
        '소비자 논리적 타일'을 '생산자 논리적 요구사항'으로 '역-변환.
        """
        # [중요] 'propagated_tile_req'는 역-변환 과정에서 
        # '논리적 뷰'의 형상이 계속 바뀌는 것을 추적합니다.
        propagated_tile_req = list(consumer_logical_tile)
        
        reversed_map = list(reversed(layout_map))
        
        for i, op_node in enumerate(reversed_map):
            # op_node는 'torch.fx.Node' 객체.
            target_str = str(op_node.target) 
            args = op_node.args               
            
            # 'cat' 분기 처리를 위해 역경로의 다음 노드를 확인
            next_node_in_path = reversed_map[i+1] if i + 1 < len(reversed_map) else producer_node

            # --- 1. permute / transpose ---
            # Forward: Input[A, B, C] -> Output[A, C, B] (dims=[0, 2, 1])
            # Backward: Output[A, C, B] (req) -> Input[A, B, C] (req)
            if "permute" in target_str or "transpose" in target_str:
                dims = args[1] # fx.Node.args[1] (예: (0, 2, 1))
                
                # 1a. 역순열(inv_dims) 계산
                inv_dims = [0] * len(dims)
                for j, d in enumerate(dims): 
                    inv_dims[d] = j # 예: [0, 2, 1]
                
                # 1b. 역순열 적용 (축 순서 복원)
                new_tile = [1] * len(dims)
                for j, d in enumerate(inv_dims):
                    # new_tile[0] = propagated_tile_req[inv_dims[0]] = propagated_tile_req[0]
                    # new_tile[1] = propagated_tile_req[inv_dims[1]] = propagated_tile_req[2]
                    # new_tile[2] = propagated_tile_req[inv_dims[2]] = propagated_tile_req[1]
                    new_tile[j] = propagated_tile_req[d]
                propagated_tile_req = new_tile
            
            # --- 2. unsqueeze ---
            # Forward: Input[A, B] -> Output[A, 1, B] (dim=1)
            # Backward: Output[A, 1, B] (req) -> Input[A, B] (req)
            elif "unsqueeze" in target_str:
                dim = args[1] # fx.Node.args[1] (예: 1)
                if dim < 0: 
                    dim += len(propagated_tile_req)
                propagated_tile_req.pop(dim) # 1차원 제거

            # --- 3. squeeze ---
            # Forward: Input[A, 1, B] -> Output[A, B] (dim=1)
            # Backward: Output[A, B] (req) -> Input[A, 1, B] (req)
            elif "squeeze" in target_str:
                dim = args[1] # fx.Node.args[1] (예: 1)
                if dim < 0: 
                    dim += len(propagated_tile_req)
                propagated_tile_req.insert(dim, 1) # 1차원 삽입
                
            # --- 4. expand ---
            # Forward: Input[A, 1, C] -> Output[A, B, C] (expand(..., [A, B, C]))
            # Backward: Output[A, B, C] (req) -> Input[A, 1, C] (req)
            elif "expand" in target_str:
                input_node = args[0] # expand의 입력 fx.Node
                if isinstance(input_node, torch.fx.Node) and input_node.meta:
                    # input_shape = input_node.meta.get('tensor_meta', {}).get('shape', [])
                    input_shape = list(input_node.meta['tensor_meta'].shape)
                    if input_shape:
                        new_tile = []
                        for j in range(len(propagated_tile_req)):
                            # '입력'의 shape이 1이었던 축을 1로 되돌립니다 (Un-Broadcast)
                            if j < len(input_shape) and input_shape[j] == 1 and propagated_tile_req[j] > 1:
                                new_tile.append(1) 
                            else:
                                new_tile.append(propagated_tile_req[j])
                        propagated_tile_req = new_tile
            
            # --- 5. cat ---
            # Forward: InputA[A, B], InputB[A, C] -> Output[A, B+C] (dim=1)
            # Backward: Output[A, B+C] (req) -> InputA[A, B] (req) OR InputB[A, C] (req)
            # elif "cat" in target_str:
            #     if not next_node_in_path: continue # 경로의 끝, 추적 불가
                
            #     cat_inputs_list = args[0] # fx.Node 리스트 [neg_1, slice_6]
            #     cat_dim = args[1]
            #     if cat_dim < 0: 
            #         cat_dim += len(propagated_tile_req)

            #     try:
            #         # 내가 추적 중인 'producer_node'가 cat 입력 중 몇 번째인지 확인
            #         input_index = cat_inputs_list.index(next_node_in_path)
            #     except ValueError:
            #         continue # 현재 경로가 cat의 입력이 아님

            #     # 이 경로(next_node_in_path)의 '물리적 Shape'을 가져옴
            #     if next_node_in_path.meta:
            #         # input_shape = next_node_in_path.meta.get('tensor_meta', {}).get('shape', [])
            #         input_shape = next_node_in_path.args[1]
            #         if input_shape:
            #             input_dim_size = input_shape[cat_dim]
            #             # 'cat'으로 합쳐지기 전의 타일 크기로 '제한(clamp)'
            #             propagated_tile_req[cat_dim] = min(propagated_tile_req[cat_dim], input_dim_size)

            # --- 6. slice / clone ---
            elif "slice" in target_str or "clone" in target_str:
                # 'slice'와 'clone'는 '타일 형상(Shape)' 자체는 변경하지 않습니다.
                # (오프셋이나 값만 변경)
                continue # Pass-through
                
            # --- 7. reshape / view ---
            elif "reshape" in target_str:
                # (1) '입력' 형상 (예: 3D [1, 39, 4096])
                input_node = args[0]
                input_shape = []
                if isinstance(input_node, torch.fx.Node) and input_node.meta:
                    # input_shape = input_node.get('tensor_meta', {}).get('shape', [])
                    input_shape = list(input_node.meta['tensor_meta'].shape)
                
                # (2) '출력' 형상 (예: 2D [39, 4096])
                output_shape = args[1]
                
                # -1 있으면 input size에서 나눈 값으로 채우는 방식
                if -1 in output_shape:
                    input_size = math.prod(input_shape)
                    output_element = [i if i!=-1 else 1 for i in output_shape]
                    output_size = math.prod(output_element)
                    minus_size = input_size//output_size
                    output_shape = [i if i!= -1 else minus_size for i in output_shape]
                
                try:
                    # [휴리스틱] 
                    # 1. 논리적 타일이 요구하는 tensor size 계산
                    # reshape을 해도 요구하는 size는 같기 때문에 이 값을 소진하면서 요구하는 tensor size가 같도록 함.
                    requested_elements = math.prod(consumer_logical_tile)
                    
                    # 2. '입력 형상(input_shape)'을 기준으로 새 타일을 만듭니다.
                    new_tile = list(input_shape)
                    
                    element_to_fill = requested_elements
                    # 가장 안쪽 stride가 연속적이라고 가정
                    current_stride = 1
                    
                    for j in reversed(range(len(new_tile))):
                        dim_size = input_shape[j]
                        if dim_size == 0:
                            new_tile[j] = 0
                            continue
                        
                        element_for_dim = math.ceil(element_to_fill / current_stride)
                        
                        tile_dim = min(dim_size, element_for_dim)
                        
                        new_tile[j] = tile_dim
                        
                        current_stride *= dim_size
                        
                    propagated_tile_req = new_tile
                    
                except Exception:
                    # '역-변환' 실패 시, '단계 8'로 위임
                    pass
                
        # --- 만약 위의 Aten IR 정보를 파악해도 DIMENSION이 안 맞춰지는 경우 : 현재는 없음
        # (예: 전파 결과가 4D [1, 5, 10, 200]인데, original_shape이 2D [100, 200]인 경우)
        if original_shape and len(propagated_tile_req) != len(original_shape):
            # [수정] 1이 아닌 타일 값들을 추출 (순서 유지)
            non_one_vals = [v for v in propagated_tile_req if v > 1]
            
            final_tile = [1] * len(original_shape)
                        
            propagated_tile_req = final_tile

        return propagated_tile_req
        
        
    # # orig layout에 어떻게 index가 mapping되는지를 찾기 위해 Aten IR을 분석
    def _find_layout_map(self, in_buf_name, write_buf_name):
        
        # 해당 buf_name에서부터 op의 write buffer까지의 과정을 모두 따라가서(Aten IR) 해당 PATH에 어떤 layout op가 있는지 판별
        # Aten IR에서 해당 input buffer_name을 가지는 op가 어떤 연산을 최종적으로 생성하는 것인지?
        producer_aten_code = None
        if in_buf_name in self.graph_buffers_map:
            buf_obj = self.graph_buffers_map[in_buf_name]
        elif in_buf_name in self.graph_input_args_map:
            buf_obj = self.graph_input_args_map[in_buf_name]
        
        producer_aten_node = buf_obj.origin_node
        
        if producer_aten_node is None and buf_obj.origins:
            # 만약 origin_node가 None인 경우 origins의 첫번째 노드를 생산자로 가정?
            producer_aten_node = list(buf_obj.origins)[0]
        
        # 해당 producer_aten_node를 사용하는 consumer set 찾기(e.g. addmm_1을 reshape, view하는 연산들이 있는지 확인하기 위함)
        # 즉 op에서 연산하는 모든 Aten IR nodes를 반환하기 위함.(producer node -> consumer node로 확인하면서 보기 위함)
        consumer_nodes_set = set(self.graph_buffers_map[write_buf_name].origins)
        
        queue = [(producer_aten_node, [])]
        visited = {producer_aten_node}
        
        final_path = [] 


        while queue:
            current_node, path = queue.pop(0)
            for user_node in current_node.users:
                if user_node in visited:
                    continue
            
                # 6. '레이아웃 연산'인지 판별
                if self._is_layout_op(user_node): 
                    visited.add(user_node)
                    new_path = path + [user_node]
                    
                    # '레이아웃 연산' 자신이 '소비자'일 수 있음 (예: op6의 'cat_1')
                    if user_node in consumer_nodes_set:
                        final_path = new_path
                        queue.clear()
                        break
                    
                    queue.append((user_node, new_path))
            
                # 7. '일반 연산'인지 판별
                else:
                    if user_node in consumer_nodes_set:
                        # '일반 연산'이자 '소비자'를 찾음 (퓨전의 끝)
                        # 'path'는 이 소비자 직전까지의 '레이아웃 맵'입니다.
                        final_path = path 
                        queue.clear()
                        break
                    
                    # [핵심 수정] '일반 연산'이 소비자가 아니면, 'path'를 *유지*한 채 계속 탐색
                    visited.add(user_node)
                    queue.append((user_node, path)) # 'path'를 리셋하지 않음
                    
            if final_path: # 큐를 비우기 위해
                break  
            
        return final_path
        
        
    def _is_layout_op(self, node: torch.fx.Node) -> bool:
        """이 Aten IR node가 레이아웃 변경 연산인지 확인"""
        target_str = str(node.target)
        return any(op in target_str for op in [
            "reshape", "view", "permute", "transpose", "unsqueeze", "expand"
        ])   
    
            
    # 불확실하게 propagation 될 수 밖에 없음 -> 다른 logic 필요
    #여기에서 말하는 output_tile은 여러 tile configuration 중에서 하나인 것임
    def propagate_input_tile(self, output_tile, read_deps, write_deps, reduction, is_reduction, output_layout, results):
        
        input_tile = {}
        # output_tile = list(output_tile)
        # for write in write_deps.__getstate__():
        #write buffer의 각 dimension size 곱(write buffer는 1개임.)
        write_size = math.prod(write_deps.__getstate__()[0].ranges.values())
        # mm은 나중에 처리
        # pointwise/broadcast 처리
        if not is_reduction :
            # for output_tile_config in output_tile:
            # 만약, [4096, 4096]이런식으로 나오게 되면 어떤게 broadcast축인지 알기 어렵기 때문에 명확하게 하려면 parsing을 해서 data 내부의 inner_fn을 확인해서 어떤 index가 broadcast, reduction 축인지 알 수 있다.
            # 단, reduction은 따로 처리하기 위해 reduction이 None일 때를 조건으로 한다.
            # 만약 read, write dependencies의 각 dimension size를 곱했을 때 같으면 pointwise 연산
            # node.read_writes.reads.__getstate__()[]로 index, range, sizes 모두 접근 가능
            # dependencies하나씩 순회하면서 size 확인
            
            # results = self.extract_info_from_inner_fn(inner_fn)
            if results is not None:
                modular_result = results[0]

            for read in read_deps.__getstate__():
                # 실제로 사용하는 index를 알아야지 정확한 tile size를 알 수 있다.
                all_symbols = read.index.free_symbols
                
                # c0, c1과 같은 index만을 확인하기 위함
                loop_variables = {
                    s for s in all_symbols 
                    if s.name.startswith('c') and s.name[1:].isdigit()
                }
                
                #read buffer의 각 dimension size 곱
                read_size = 1
                for var in loop_variables:
                    read_size *= read.ranges[var]
                # read_size = math.prod(read.ranges.values())
                input_tile[read.name] = []
                modular_tile = []
                #modularIndexing있는지 확인(None 혹은 list)
                
                #만약 read write buffer size가 같을 때 내부적으로 ModularIndexing이 있는지까지 확인해서 없으면 pointwise, 있으면 ModularIndexing에 대한 propagate 수행
                # Modular Indexing은 buffer size는 계속 같은 size로 나온다
                if read_size == write_size:
                    if results is not None and read.name == modular_result["buf"]:
                        source = modular_result["source"]
                        axis = modular_result["modular_axis"]
                        group = modular_result["all_axes"]
                        param = modular_result["modular_params"]
                        for i in range(len(output_tile)):
                            #modular index로 채워야 함
                            if i == axis:
                                if source == "ModularIndexing":
                                #ModularIndexintg(i, x, y) = (i/x) % y
                                # 이렇게 해서 몇개의 요소를 참조해야하는지 고정한다.(몇개의 요소를 반복적으로 참조할지)
                                # 결국 y가 결정하는게 몇개의 요소를 반복해서 참조할지를 정하는 것으로 보인다.
                                    modular_tile.append((output_tile[i]/param[0])%param[1] + 1)
                                else:
                                    modular_tile.append((output_tile[i]//param + 1))
                            elif i in group:
                                modular_tile.append(output_tile[i])
                            # 만약 axis에 없으면 다 1로 채워야 함. 왜냐하면 해당 축은 원래 indexing하지 않는데 loop size를 맞추기 위해 늘려놓은 축이기 때문에 실제 shape에서는 사용되지 X
                            else:
                                modular_tile.append(1)
                        
                        input_tile[read.name] = modular_tile
                    #modularIndexing의 buffer 이름과 같은게 없으면 pointwise 연산
                    else:
                        input_tile[read.name] = output_tile

                #broadcast 연산인 경우 size가 다르다.
                #layout을 순회하면서 size의 값을 broadcast축이 아닌 것으로 나눈 값이랑 같은 것을 1로 바꾼다.
                #즉, layout의 dimension을 하나하나 순회하면서 나눈 값과 같은 것만 1로 바꾼다.
                #broadcast 축은 candidate의 i와 비교하면 안되고 원래 output shape과 비교해야 한다.(find broadcast axis)
                #broadcast 혹은 ModularIndexing일 수 있다.
                else :                
                    broadcast_tile = []
                    for i in range(0, len(output_tile)):
                        axis = self.find_broadcast_axis(output_layout, write_size/read_size)
                        if i == axis:
                            broadcast_tile.append(1)
                        else:
                            broadcast_tile.append(output_tile[i])
                    input_tile[read.name] = broadcast_tile
                    
                
        #reduction 처리
        else:
            #위와 비슷하게 size가 같으면 그냥 pointwise로 생각하고
            #size가 다르면 reduction으로 분류한다.
            # for output_tile_config in output_tile:
            for read in read_deps.__getstate__():
                #read buffer의 각 dimension size 곱
                all_symbols = read.index.free_symbols
                
                # c0, c1과 같은 index만을 확인하기 위함
                loop_variables = {
                    s for s in all_symbols 
                    if s.name.startswith('c') and s.name[1:].isdigit()
                }
                # read_size = math.prod(read.ranges.values())
                read_size = 1
                for var in loop_variables:
                    read_size *= read.ranges[var]
                #pointwise 연산인 경우 size가 같다.
                #이런 경우에는 output_tile과 tile이 같다.
                input_tile[read.name] = []
                
                if read_size == write_size :
                    input_tile[read.name] = output_tile

                else :
                    reduction_tile = []
                    # 어떤 축이 reduction 축인지 확인할 수 있는 방법?? 일단은 output shape에서 1을 가지는 index 중에 가장 큰 index가 reduction 축이 된다고 가정하고 해보자.
                    # To do
                    # 실제 reduction 축에 대해서 찾아야 함(mark가 reduction_axis를 알려주는 flag로 바뀌어야 함)
                    # 각 output tile 축을 순회하면서 reduction 축에는 reduction range를 넣는 logic
                    # find reduction axis to put reduction range
                    
                    # 해당 코드도 고쳐야 함.
                    # reduction axis가 여러개가 될 수 있다. list로 저장
                    # reduction range도 list형식으로 올 수 있다.
                    reduction_axis = self.find_reduction_axis(output_layout)
                    
                    for i in range(0, len(output_tile)):
                       
                        if i == reduction_axis:
                            reduction_tile.append(reduction)
                        else:
                            #reduction 축 외에는 output tile shape과 그대로 가져간다.
                            reduction_tile.append(output_tile[i])
                    
                    input_tile[read.name] = reduction_tile
        return input_tile
    
    
    # output_axes : node.node.layout의 size를 통해 얻을 수 있음
    # read_deps_map : node.read_writes.reads를 통해 얻을 수 있음
    # reduction_axes : node.node.data의 reduction_ranges를 통해 알 수 있음
    def build_op_entry(self, node_name, output_layout, read_deps, write_deps, reduction_ranges, is_reduction, inner_fn, node):
        
        op_entries = []
        # can_fuse에서 사용하기 위함
        tiles = []
        tile_maps = {}
        # generate output tile configs
        out_tiles = self.gen_output_tile_config(output_layout.size, write_deps)
        
        # ModularIndexing이 있는지 inner_fn을 통해서 확인한다.(parsing)
        # reduction에는 ModularIndexing이 없으니 pointwise 연산에만 results를 반환하게 한다.
        if not is_reduction and read_deps is not None:
            results = self.extract_info_from_inner_fn(str(read_deps))
        else:
            results = None
        
        tile_maps[node_name] = []
        # mm 연산에 대해서는 input tile propagate 없이 output tile만 확인한다.
        if read_deps is None:
            for tile_entry in out_tiles:
                # op_entries.append({'node_name': node_name, 'output_tile': tile_entry, 'input_tile': None, 'node': node, 'output_layout': output_layout.size, 'reduction' : None})
                op_entries.append({'node_name': node_name, 'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile': None, 'node': node, 'output_layout': output_layout.size, 'reduction' : None})
                
                tile_maps[node_name].append({'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile': None, 'node': node, 'output_layout': output_layout.size, 'reduction' : None})
        else:
        # 각 output tiles에 대해서 input tile configuration을 고르게 된다.
            if not output_layout.size:
                output_layout.size = [1] 

            for tile_entry in out_tiles:
                t_out = tile_entry['candidates']
                #output tile의 모든 candidate을 순회한다.
                #리스트로 넘겨서 위의 로직에 문제가 없게 하기 위함
                if not isinstance(t_out, list):
                    t_out = list(t_out)
                inputs = {}
                # generate input tile configs from read dependencies
                #inputs는 dictionary형태로 buffer이름과 input tile을 저장하는게 목표
                
                inputs = self.propagate_input_tile(t_out, read_deps, write_deps, reduction_ranges, is_reduction, output_layout.size, results)
                # op_entries.append({'node_name': node_name, 'output_tile': tile_entry, 'input_tile':inputs ,'node': node, 'output_layout': output_layout.size, 'reduction' : reduction_ranges})
                op_entries.append({'node_name': node_name, 'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile':inputs ,'node': node, 'output_layout': output_layout.size, 'reduction' : reduction_ranges})

                
                tile_maps[node_name].append({'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile':inputs ,'node': node, 'output_layout': output_layout.size, 'reduction' : reduction_ranges})
        
        node.tile_info = tile_maps
                
        return op_entries
    
    def build_op_entry2(self, node_name, output_layout, read_deps, write_deps, reduction_ranges, is_reduction, inner_fn, node):
        
        # 실제로 inner_fn이 존재하는 경우에만 수행(elementwise, reduction) => mm은 inner_fn이 없음
        if inner_fn is not None:
            self.tracker.process_function(inner_fn)
        
        op_entries = []
        # can_fuse에서 사용하기 위함
        tiles = []
        tile_maps = {}
        # generate output tile configs
        out_tiles = self.gen_output_tile_config(output_layout.size, write_deps)
        
        tile_maps[node_name] = []
        # mm 연산에 대해서는 input tile propagate 없이 output tile만 확인한다.
        if isinstance(node.node, ir.MultiTemplateBuffer):
        # if read_deps is None:
            for tile_entry in out_tiles:
                t_out = tile_entry['candidates']
                #output tile의 모든 candidate을 순회한다.
                #리스트로 넘겨서 위의 로직에 문제가 없게 하기 위함
                if not isinstance(t_out, list):
                    t_out = list(t_out)
                # 다른 방식의 propagation을 통해서 input_tile을 저장해야 함.(V.graph를 사용)
                # addmm의 경우 read_dep가 3개있고, mm인 경우 read_dep가 2개 있음.
                # 두 경우를 나누어서 propagation하면 될 듯
                
                inputs, reduction_K = self.propagation_input_tile_for_mm(
                    t_out,
                    read_deps,
                    write_deps,
                    self.graph_buffers_map,
                    self.graph_input_args_map
                )
                if inputs is None:
                    print("No addmm or mm operation with MultiTemplateBuffer", node)
                    op_entries.append({'node_name': node_name, 'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile': None, 'node': node, 'output_layout': output_layout.size, 'reduction' : None, 'reduction_list': []})
                    tile_maps[node_name].append({'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile': None, 'node': node, 'output_layout': output_layout.size, 'reduction' : None, 'reduction_list': []})
                
                else:
                    op_entries.append({'node_name': node_name, 'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile': inputs, 'node': node, 'output_layout': output_layout.size, 'reduction' : [reduction_K], 'reduction_list': []})
                    tile_maps[node_name].append({'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile': inputs, 'node': node, 'output_layout': output_layout.size, 'reduction' : [reduction_K], 'reduction_list': []})
                
        # pointwise/reduction 처리
        else:
            if not output_layout.size:
                output_layout.size = [1] 

            for tile_entry in out_tiles:
                t_out = tile_entry['candidates']
                #output tile의 모든 candidate을 순회한다.
                #리스트로 넘겨서 위의 로직에 문제가 없게 하기 위함
                if not isinstance(t_out, list):
                    t_out = list(t_out)
                
                inputs, reduction_list = self.propagation_input_tile(
                    t_out,              # (list) output_tile 후보
                    write_deps.__getstate__()[0].name,
                    read_deps,
                    reduction_ranges,
                    is_reduction,
                    self.tracker,       # (DependencyTracker) 파싱된 정보
                    self.graph_buffers_map, # (dict) Stride 조회를 위한 맵
                    self.graph_input_args_map
                )
                
                is_valid_tile = True
                for buf_name, tile_info in inputs.items():
                    if tile_info is None or (isinstance(tile_info, str) and "INVALID" in tile_info):
                        is_valid_tile = False
                        break
                if is_valid_tile:
                    op_entries.append({'node_name': node_name, 'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile':inputs ,'node': node, 'output_layout': output_layout.size, 'reduction' : reduction_ranges, 'reduction_list' : reduction_list})
                    tile_maps[node_name].append({'output_buf_name': tile_entry['output_tile'], 'output_tile' : tile_entry['candidates'], 'grid_size' : tile_entry['grid_size'], 'input_tile':inputs ,'node': node, 'output_layout': output_layout.size, 'reduction' : reduction_ranges, 'reduction_list' : reduction_list})
        
        
        node.tile_info = tile_maps
        return op_entries
    
    
    def propagation_input_tile_for_mm(self, output_tile_candidate, read_deps, write_deps, buffer_map, input_arg_map):
        # addmm, mm 연산 비교
        try:
            output_buf_name = write_deps.__getstate__()[0].name
            # 2D, 3D를 모두 고려하기 위함.
            output_shape = buffer_map[output_buf_name].layout.size
            M, N = output_shape[-2], output_shape[-1]
            
            # tile이 2D로 오는 경우
            if len(output_tile_candidate) == 2:
                tile_M, tile_N = output_tile_candidate
                batch_with_M = [*output_shape[:-2], tile_M]

            else:
                tile_M, tile_N = output_tile_candidate[-2], output_tile_candidate[-1]
                batch_with_M = output_tile_candidate[:-1]
        
        except Exception as e :
            return None, None
        
        num_reads = len(read_deps)
        
        # mm 혹은 addmm이 아닌 경우에는 None 반환
        if num_reads not in (2, 3):
            return None, None
        
        input_names = [dep.name for dep in read_deps.__getstate__()]
        input_shapes = {}
        
        for name in input_names:
            if name in buffer_map:
                input_shapes[name] = []
                input_shapes[name] = buffer_map[name].layout.size
            else :
                input_shapes[name] = []
                input_shapes[name] = input_arg_map[name].layout.size

        # A @ B + C 를 정하기 위한 초기화
        A_name, B_name, C_name = None, None, None
        K = -1
        
        propagated_tiles = {}
        
        # --- Case 0: Outer Product[외적] (A[M] @ B[N]) ---
        # K가 1인 matmul을 의미
        # 즉, A, B를 둘다 reshape하고 matmul하는 경우임.
        for name1, name2 in itertools.permutations(input_names, 2):
            shape1 = input_shapes[name1]
            shape2 = input_shapes[name2] 

            # 유효 Shape (1 무시)
            eff_shape1 = [dim for dim in shape1 if dim > 1]
            eff_shape2 = [dim for dim in shape2 if dim > 1]

            # A가 [M]이고 B가 [N]인지 확인
            if eff_shape1 == [M] and eff_shape2 == [N]:
                A_name, B_name = name1, name2
                K = 1 # Outer product는 K=1인 Matmul
                
                # [전파 로직 0: Outer Product]
                # A의 타일: [64] -> [tile_M] (원본 차원 유지)
                tile_A = list(shape1)
                tile_A[shape1.index(M)] = tile_M # 원본 [64]에서 64의 위치를 찾아 tile_M으로 교체
                
                # B의 타일: [1, 1, 39] -> [1, 1, tile_N] (원본 차원 유지)
                tile_B = list(shape2)
                tile_B[shape2.index(N)] = tile_N # 원본 [1,1,39]에서 39의 위치를 찾아 tile_N으로 교체

                propagated_tiles = { A_name: tile_A, B_name: tile_B }
                break
        
        # --- Case 1: 표준 Matmul (A@B) ---
        # 뭐가 matmul(A@B)에서 A, B를 담당하는지 알기위해서 조합을 찾아봄.(layout으로 특정 가능)
        if not A_name:
            for name1, name2 in itertools.permutations(input_names, 2):
                
                shape1 = input_shapes[name1]
                shape2 = input_shapes[name2]
                
                # 최소 2차원 행렬인지를 확인(아니면 bias일 확률이 무수히 높음)
                if len(shape1) < 2 or len(shape2) < 2:
                    continue
                
                # name1 = A, name2 = B
                if shape1[-2] == M and shape2[-1] == N and shape1[-1] == shape2[-2]:
                    A_name, B_name = name1, name2
                    K = shape1[-1]
                    
                    tile_A = [*batch_with_M, K]
                    propagated_tiles[A_name] = tile_A
                    
                    # 원래 B의 layout에서 batch만큼을 가져오기 위함
                    shape_B = input_shapes[B_name]
                    tile_B = [*shape_B[:-2], K, tile_N]
                    propagated_tiles[B_name] = tile_B
                    break
        
        # --- Case 2: A @ B.T ---
        # Transposed Matmul 시도(A @ B.T)
        if not A_name:
            for name1, name2 in itertools.permutations(input_names, 2):
                shape1 = input_shapes[name1] 
                shape2 = input_shapes[name2] 

                if len(shape1) < 2 or len(shape2) < 2: 
                    continue

                # [A @ B.T]: (..., M, K) @ (..., N, K).T
                if shape1[-2] == M and shape2[-2] == N and shape1[-1] == shape2[-1]:
                    A_name, B_name = name1, name2
                    K = shape1[-1] # K는 A[-1] 또는 B[-1]
                    
                    # [전파 로직 2]
                    tile_A = [*batch_with_M, K]
                    shape_B = input_shapes[B_name]
                    tile_B = [*shape_B[:-2], tile_N, K] # B.T의 타일이므로 [..., tile_N, K_full]
                    propagated_tiles = { A_name: tile_A, B_name: tile_B }
                    break
            
        # --- Case 3: MHA Reshape(A)@B ---
        # MHA Reshape Matmul 시도(Reshape(A)@ B)
        if not A_name:
            for name1, name2 in itertools.permutations(input_names, 2):
                shape1 = input_shapes[name1]
                shape2 = input_shapes[name2]
                
                if len(shape1)< 2 or len(shape2) < 2:
                    continue
                
                if shape1[-2] == M and shape2[-1] == N:
                    k_dim_A = shape1[:-2] + shape1[-1:]
                    k_full_A = math.prod(k_dim_A)
                    
                    k_full_B = shape2[-2]
                    
                    # K (Reshape) 일치 확인
                    if k_full_A == k_full_B:
                        A_name, B_name = name1, name2
                        K = k_full_A # K_full
                        
                        # [특수 전파 로직]
                        # A의 타일은 원본 Shape(예: 4D)을 따름
                        # M차원만 tile_M으로 교체
                        tile_A = list(shape1)
                        tile_A[-2] = tile_M
                        propagated_tiles[A_name] = tile_A
                        
                        # B의 타일은 원본 Shape(예: 2D)을 따름
                        # N차원은 tile_N, K차원은 K_full
                        tile_B = list(shape2)
                        tile_B[-1] = tile_N
                        tile_B[-2] = K # K_full
                        propagated_tiles[B_name] = tile_B
                        break
        
        # --- Case 4: FFN Reshape(A)@B.T ---
        if not A_name:
            for name1, name2 in itertools.permutations(input_names, 2):
                shape1 = input_shapes[name1] # A? (..., M, ...K_head)
                shape2 = input_shapes[name2] # B? (N, K_full)

                if len(shape1) < 2 or len(shape2) < 2: continue
                
                # M, N 일치 확인
                if shape1[-2] == M and shape2[-2] == N:
                    # A의 K_full 계산: M차원(-2)을 제외한 모든 차원의 곱
                    k_dims_A = shape1[:-2] + shape1[-1:]
                    k_full_A = math.prod(k_dims_A)
                    
                    # B의 K_full 계산: K차원(-1)
                    k_full_B = shape2[-1]
                    
                    if k_full_A == k_full_B:
                        A_name, B_name = name1, name2
                        K = k_full_A
                        
                        # [전파 로직 4]
                        # A의 타일: 원본 Shape에서 M차원만 교체
                        tile_A = list(shape1); tile_A[-2] = tile_M
                        propagated_tiles[A_name] = tile_A
                        # B의 타일: 원본 Shape에서 N차원, K차원 교체
                        tile_B = list(shape2); tile_B[-2] = tile_N; tile_B[-1] = K
                        propagated_tiles[B_name] = tile_B
                        break
        
        
        if not A_name:
            return None, None
        
        # addmm인 경우 : 위에서 찾은 A,B를 제외한 argument가 bias가 된다.(C가 bias가 됨)
        if num_reads == 3:
            C_name = (set(input_names) - {A_name, B_name}).pop()
            shape_C = input_shapes[C_name]
            tile_C = list(shape_C)
            
            if shape_C[-1] == N:
                tile_C[-1] = tile_N
            
            if shape_C[-1] == M:
                tile_C[-2] = tile_M
                
            propagated_tiles[C_name] = tile_C        
            
        return propagated_tiles, K
        
        
    # 구 버전 inner_fn parsing 방법
    def extract_info_from_inner_fn(self, read_dep_str):
        results = []
        
    # 1. reads 버퍼 문자열을 MemoryDep 항목별로 분리
        deps = re.findall(r'MemoryDep\((.*?)\)', read_dep_str)
        
        modular_found_anywhere = False
        for dep in deps:
            buf_name = dep[0]
            dep_content = dep[1]
            # 2. ModularIndexing 패턴 검색
            mod_match = re.search(r'ModularIndexing\(c(\d+),\s*(\d+),\s*(\d+)\)', dep_content)
            
            # 3. 정수 나눗셈 (//) 패턴 검색
            div_match = re.search(r'c(\d+)\s*//\s*(\d+)', dep_content)
            
            if mod_match:
                # ModularIndexing 정보 추출(각 축은 항상 1을 더해줘야 dimension이 맞다.)
                modular_found_anywhere = True
                mod_axis = int(mod_match.group(1))+1
                mod_params = (int(mod_match.group(2)), int(mod_match.group(3)))
                
                # 모든 관련 축 찾기
                all_axes = sorted([int(m+1) for m in re.findall(r'c(\d+)', dep_content)])
                
                results.append({
                    "buf" : buf_name,
                    "source": "ModularIndexing",
                    "all_axes": all_axes,
                    "modular_axis": mod_axis,
                    "param": mod_params
                })
                
            elif div_match:
                # 정수 나눗셈 정보 추출
                modular_found_anywhere = True
                div_axis = int(div_match.group(1))+1
                divisor = int(div_match.group(2))
                
                # 모든 관련 축 찾기
                all_axes = sorted([int(m+1) for m in re.findall(r'c(\d+)', dep_content)])
                
                results.append({
                    "buf" : buf_name,
                    "source": "Integer Division",
                    "all_axes": all_axes,
                    "modular_axis": div_axis,
                    "param": divisor
                })
                
        if not modular_found_anywhere:
            return None
                    
        return results
        
    # general 하지 않기 때문에 위험한 코드
    # reduction axis를 받아서 가져와야 함
    def find_reduction_axis(self, output_layout):
        index = len(output_layout)-1
        #output_layout의 각 차원을 거꾸로 순회하면서 1을 만나면 해당 축을 reduction축으로 가정한다.(아직은 어떻게 reduction축을 잡아야할지 모르겠다. 일단 llama 패턴에서는 해당 관점이 가능하다. 다른 모델도 해보자.)
        for i in reversed(output_layout):
            if i == 1:         
                axis = index
                return axis
            index -=1
        # output_layout에 scalar 결과가 저장되는 경우
        return index
    
    
    def find_broadcast_axis(self, output_layout, broadcast_size):
        index = 0
        for i in output_layout:
            if broadcast_size == i:
                return index
            index += 1

###### implement fusion grouping
    def flatten_tile_map(self, tile_map):
        #가장 바깥쪽의 list을 flattening
        flat =[]
        for item in tile_map:
            if isinstance(item, list):
                flat.extend(item)
            else:
                flat.append(item)
        return flat
    
    def group_by_node(self, tile_map):
        #node_name을 기준으로 input tile, output tile grouping
        flat = self.flatten_tile_map(tile_map)
        groups = defaultdict(list)
        for entry in flat:
            if not isinstance(entry, dict):
                continue
            name = entry.get('node_name')
            if name is None:
                continue
            groups[name].append(entry)
        return dict(groups)
    
    def shapes_equal(self, output_tile_shape, input_tile_shape):
        #순서 달라도 shape 비교할 수 있도록 하고 싶음
        if output_tile_shape == input_tile_shape:
            return True
        else:
            if len(output_tile_shape) > len(input_tile_shape):
                # 첫번째 차원이 1이라면 불필요한 차원이기 때문에 지우고 비교하는것 가능
                # sort는 reordering의 효과를 비슷하게 내기 위해서(각각의 요소를 일일이 검사하지 않고 sort해서 비교하기 위해서)
                # sort했을 때 같으면 요소별로 모두 동일하다는 의미이기 때문에 fusion 가능하다고 할 수 있다.
                output_filtered = [x for i,x in enumerate(output_tile_shape) if not (i==0 and x == 1)]
                return sorted(output_filtered) == sorted(input_tile_shape)
            else:
                input_filtered = [x for i,x in enumerate(input_tile_shape) if not (i==0 and x == 1)]
                return sorted(input_filtered) == sorted(output_tile_shape)
    
    
    # def compute_reg_usages(self, mapping_info, arch: arch_A100):
        # fusion group의 각 node의 index를 순회하면서 tile shape을 얻어서 곱하고
        # 해당 node의 data type을 곱한 값들 중에서 max값을 찾고 2배 한 값을 register usage로 정한다.

    
    # def compute_shared_memory_cost(self, mapping_info):
        # welder에서 하는 내용을 확인해봐야할 듯
        # 아니면 source부터 하나씩 shared에 저장하고 다음 레벨로 넘어갈 때마다
        # deallocation해서 shared memory max를 구해야하나?
        # cached 되는 stage를 명확하게 구해야 함.

    # welder like fusion grouping(Version.1)
    # 너무 비효율적인 알고리즘 개선 필요          
    def group_op(self, tile_map):
        fused_nodes = OrderedSet(self.nodes)
        visited = set()
        final_fusion_groups = []
        source_node = []
        
        final_mapping_info = {}
        entire_final_mapping_info = {}
        # output buffer를 사용하는 모든 node를 반환하기 위해서
        buffer_names_grouping = collections.defaultdict(list)
        for node in self.nodes:
            if self.unfusable_node(node):
                continue
            for buf in node.used_buffer_names():
                buffer_names_grouping[buf].append(node)
        
        # tile map을 사용하기 위해서
        nodes = list(tile_map.keys())

        #topological sort된 node 순서로 queue에 넣어서 tile을 확인하고 싶음
        for selfnode in self.nodes:
            final_group = []
            # mm연산에 대해서도 그냥 한번 수행해봐도 문제는 없을 듯. 어차피 mm연산은 source node이외에는 있을 수 없는 상황이므로
            # if isinstance(selfnode.node, ir.MultiTemplateBuffer):
            #     final_group.append(selfnode.get_name())
            #     continue
            for node_name in nodes:
                if node_name not in visited and node_name == selfnode.get_name():
                    group = []
                    # final_group = []
                    fusion_groups =[]
                    queue = collections.deque([node_name])
                    visited.add(node_name)
                    group.append(node_name)
                    # 맨처음에 시작되는 source node를 알기위해서
                    # 여기로 오는 경우는 output node가 
                    source_node.append(node_name)
                    source_length = len(source_node)-1
                    final_group.append(node_name)
                    
                    
                    # 그리고 source node 정보도 저장해야 함.
                    # 이전의 tile 정보를 모두 담고 있는 리스트
                    entire_common_tile = {}
                    fusion_group_tile_info = []
                    final_common_tile = {}
                    output_node = []
                    #output node 중에서도 내부 소비는 없지만 실제로 이어질 수 있는 노드가 없는 경우에는 output node에서 제외하기 위함
                    no_output_node = []
                    while queue:
                        possible_consumer_fusion_groups =[]
                        current_node = queue.popleft()
                        current_ops = tile_map[current_node]
                        nodes_path = []
                        
                        current_node_output_buffer_name = tile_map[current_node][0]['output_buf_name']
                        
                        
                        # current node의 output buffer를 사용하는 모든 node를 가져옴
                        for buf_name in buffer_names_grouping.keys():
                            if current_node_output_buffer_name == buf_name :
                                # buffer를 사용하는 모든 op를 찾는 과정
                                for op_name in buffer_names_grouping[buf_name]:
                                    # 자기자신은 skip한다.
                                    if op_name.get_name() == current_node:
                                        continue
                                    # 만약 fusion group 내에 이미 존재하는 node라면 skip
                                    # fusion group에는 지금까지 grouping한 node의 묶음에 대한 결과들이 저장되어있음
                                    
                                    # 만약 tile map에 저장되어있지 않는 이름이면 continue
                                    elif op_name.get_name() not in nodes:
                                        continue
                                    
                                    # 일단 mm은 skip
                                    elif isinstance(tile_map[op_name.get_name()][0]['node'].node, ir.MultiTemplateBuffer):
                                        continue
                                    
                                    else:
                                        # 현재 만들어지고 있는 fusion group에 있거나 이미 만들어진 final fusion groups 내부에 있는 node는 skip
                                        # 만약 내부에서만 사용되는 경우는 바로 output_node의 input과 비교해서 같은 것만 mapping해서 넣는다.
                                        # 아래의 경우들은 skip하면 tile information이 update되지 않기 때문에 꼭 parent node에 넣어서 propagation이 가능하도록 해야 함.
                                        
                                        # sibilings 중에서 자신의 output buffer를 사용하는 경우가 있음
                                        # 이전에 저장되어있던 parent node에 append한다.
                                        if op_name.get_name() in final_group:
                                            # for i in final_group:
                                            #     # if op_name.get_name() == i:
                                            #     #     entire_common_tile[i][0][:]['parent_node'].append(op_name.get_name())
                                            #     continue
                                            continue
                                        
                                        # 현재 다른 depth에서 자신의 output tile을 사용하는 경우가 있음
                                        elif any(op_name.get_name() in grouping_tile for grouping_tile in final_fusion_groups):
                                            for grouping_tile in final_fusion_groups:
                                                for group in grouping_tile:
                                                    # if op_name.get_name() == group:
                                                    #     entire_common_tile[group][0][:]['parent_node'].append(op_name.get_name())
                                                    continue
                                            continue
                                        
                                        else:
                                            possible_consumer_fusion_groups.append(op_name.get_name())



                        ## 이런 상황이 발생하는 이유는 아마도 mm연산에 대한 fusion을 아직 확정하지 못했기 때문으로 보인다.
                        ## 좀 더 일반화해서 fusion할 수 있는 process를 만들어야할 것 같다.
                        if (not possible_consumer_fusion_groups) and len(group) == 1:
                            # 이 경우에는 source node로 사용되지 못하고 바로 queue 밖으로 나가기 때문에 제거해야 함.
                            if node_name in source_node:
                                source_node.remove(node_name)
                            # 위에서는 output node로 묶였는데 실제로는 output으로 이을 수 없는 node만 있는 경우에는 빈 리스트가 반환되기 때문에 이런 경우에는 output node라고 볼 수 없어 제거해야 한다. 
                            continue
                        
                        # output_node 중에서도 만약 이어질 수 있는 node가 없는 경우에는 output node에서 제외시키기 위해서 정보를 저장
                        if not possible_consumer_fusion_groups :
                            if current_node in output_node:
                                no_output_node.append(current_node)
                            continue
                        
                        # current node의 consumer nodes의 tile info을 담은 딕셔너리
                        tile_map_groups = {}
                       
                        # tile_map을 돌면서 possible_output_fusion_groups가 가지는 각각의 tile을 저장
                        # tile_map에 있는 input tile 부분을 다 확인하면서 공통된게 있는지 확인해보고 grid size까지 확인했을 때 같으면 fusion group에 추가
                        
                        # source node인지 판단하고 따로 tile_map_groups 정보를 저장하기 위함
                        if current_node in source_node:
                            # tile_mapping = []
                            # grid_size = []
                            entry=[]
                            for tile_info in tile_map[current_node]:
                                if tile_map[current_node][0]['reduction'] is not None:
                                    reduction_range = tile_map[current_node][0]['reduction']
                                else:
                                    reduction_range = []
                                
                                
                                # tile_mapping.append({'output_tile' : tile_info['output_tile'], 'input_tile' : tile_info['input_tile']})
                                grid_size = self.calculate_grid_size(tile_info['output_tile'], tile_info['output_layout'])
                        
                                # tile_map_groups.append({'node_name' : tile_info['node_name'], 'output_tile' : tile_info['output_tile'], 'input_tile' : tile_info['input_tile'], 'parent_node' : None, 'sibilings' : None})
                        
                                # source node의 경우에는 input tile이랑 output tile이랑 1:1로 mapping이 아니라 m:m mapping이 되어있다. grid size도 마찬가지
                                # 이럴때는 이따가 output tile이랑 비교할 때 같은 index에 있는 걸로 접근해야 함.
                                entry.append({'output_buf_name' : tile_info['output_buf_name'],'output_tile' : tile_info['output_tile'], 'input_tile' : tile_info['input_tile'], 'grid_size' : grid_size, 'parent_node' : None, 'sibilings' : None, 'reduction': reduction_range})
                            entire_common_tile[tile_info['node_name']] = []
                            entire_common_tile[tile_info['node_name']].append(entry)

                            
                        for node_names in possible_consumer_fusion_groups:
                            # 이전에 있는 경우에는 그 정보를 그대로 사용해야 함.
                            tile_map_lists = []
                            if node_names in final_group:
                                tile_map_lists = entire_common_tile[node_names]
                                
                            else:
                                if tile_map[node_names][0]['reduction'] is not None:
                                    reduction_range2 = tile_map[node_names][0]['reduction']
                                else:
                                    reduction_range2 = []

                                for tile_info in tile_map[node_names]:
                                    
                                    # 전체 input tile에 대해서 다 가져오고 output_buffer_name만 따로 넘겨서 비교할 때 사용해야 함
                                    # tile_mapping.append({'output_tile' : tile_info['output_tile'], 'input_tile' : tile_info['input_tile'][output_buffer_name]})
                                    # 각각의 op의 현재 buffer와의 mapping 정보만을 저장 => 이렇게 하면 나중에 비교할 때 좀 더 간단해 짐.
                                    # parent 저장해서 나중에 어떤 방향으로 propagate할지 알 수 있도록 하고 propagate한 결과를 어떤 sibilings와 tile을 비교해야하는지 알기위해 sibilings를 저장
                                    grid_sizes = self.calculate_grid_size(tile_info['output_tile'], tile_info['output_layout'])
                                    tile_map_lists.append({'output_buf_name' : tile_info['output_buf_name'], 'output_tile' : tile_info['output_tile'], 'input_tile' : tile_info['input_tile'],'grid_size': grid_sizes, 'parent_node' : current_node, 'sibilings' : possible_consumer_fusion_groups, 'reduction' : reduction_range2})
                                
                            tile_map_groups[node_names] = []
                            tile_map_groups[node_names].append(tile_map_lists)
                        # tile_map_groups.append(tile_map_lists2)
                        
                        # source node까지 propagation하는 것을 보장하기 위해 만든 로직
                        
                        # 기존의 tile_map은 안 건드리고 이전 tile_map을 덮어쓰기 위한 변수
                        # 밑에서 parent node로 변경하면 copy_tile_map을 변경해야함
                        copy_tile_map = tile_map_groups
                        common_input_tiles = {}
                        
                        
                        # while문 안에서 fusion group을 확장시킬 수 있도록 여기에 들어있는 group만을 확인해서 현재 fusion하고 있는 group을 확인한다.
                        inner_fusion_group = []
                        parentNone = False
                        
                        # parent node가 source node에 도달할 때 까지 propagate을 수행
                       
                        # init_tile_list_entries = []
                        init_tile_list = []
                        common_input_tiles2 = []
                        
                        # 만약 큰 fusion group을 만드는 상황이라면 이전 consumer nodes에서 만든 input_tile을 기준으로 parent의 input_tile을 propagate해야 함
                                                
                        # welder의 경우에는 여러 consumer nodes에 대해 output node인 것들에 대해 하나의 base tile을 정해서 propagate한다.
                        # 아래의 알고리즘에서는 각 output node가 각각의 base tile을 가지는 것을 토대로 propagate를 수행해서
                        # 일단은 output nodes의 dimension이 다르더라도 reused tile shape이 같으면 fusion을 try해보는 것으로 구현했다.
                
                        
                        # 현재 consumer op들이 가지는 common tile shape mapping 정보를 저장
                        common_input_tiles = self.collect_common_input_mappings_list_of_lists(copy_tile_map, current_node_output_buffer_name)
                        
                        # common tile shape이 없다는 것은 동일한 reused tile shape을 가질 수 없다는 것을 의미한다.
                        # 이 상황에서는 이제 queue에서 나가고 새로운 node_name 부터 시작
                        if all(not v for v in common_input_tiles.values()):
                            # print("no common tile", current_node, possible_consumer_fusion_groups)
                            break
                        
                            
                        for common_tile in common_input_tiles:
                            entire_common_tile[common_tile] = []
                            entire_common_tile[common_tile].append(common_input_tiles[common_tile])

                        #output node만을 확인하기 위함
                        #내부에서 사용되는 buffer말고 외부로 나가는 buffer에 대해서 propagate하기 위함
                        read_buffer = []
                        for read_buf in entire_common_tile:
                            if tile_map[read_buf][0]['input_tile'] is None:
                                continue
                            read_buffer.append(tile_map[read_buf][0]['input_tile'])
                        
                        for consumer in entire_common_tile:
                            canOutput = True
                            current_node_output_buffer = tile_map[consumer][0]['output_buf_name']
                            # 한번이라도 output_buffer가 내부 노드의 read_buffer에서 사용되면 output node가 될 수 없다.
                            for read in read_buffer :
                                if current_node_output_buffer in read:
                                    canOutput = False
                                    continue
                                
                            if consumer in no_output_node and consumer in output_node:
                                output_node.remove(consumer)
                            
                            # 그 전에 저장되어있던 current node에 대해서 remove한다.
                            # 이제 current node에 대한 consumer가 이어지기 때문에 output node에서 제거한다.
                            # 이미 output_node에 저장되어있는 경우에만 해당 된다.
                            elif possible_consumer_fusion_groups and current_node in output_node:
                                output_node.remove(current_node)
                            
                            elif canOutput and (consumer not in no_output_node):
                                output_node.append(consumer)
                            
                             
                        
                        
                        # output node에서부터 parent node까지 각각에 대해서 propagate한 결과를 저장하고
                        # 저장된 결과를 가지고 또 교집합을 찾아서 저장하는 과정을 거쳐야 한다.
                        
                        # 다음 base tile을 위해 초기화
                        common_input_tiles = {}
                        # 해당 consumer node의 parent로 넘어가서 propagate continue
                        # 그리고 해당 parent node가 sibilings를 가지고 있다면 entire_common_tile에서 확인해서 공통된 input tile을 mapping
                        # 즉, 1:1:1로 계속 매핑해야 함. 어떤 output tile이 만들어지는 기준으로 모든 정보를 mapping해서 가지고 있어야 한다.
                        
                        
                        #output node에 parent만을 확보한다.
                        # print("1.source_node", source_node)
                        # print("2.current_node", current_node)
                        # print("3.possible_consumer_fusion-groups",possible_consumer_fusion_groups)
                        # print("4.output_nodes",output_node)
                        # for output in output_node:
                        #     parent_nodes.append(copy_tile_map[output][0][0]['parent_node']) 

                        # output nodes에 대해서 propagate하는 알고리즘
                        # 여기에서 valid 판단(input, output shape + grid size도 같은지) 
                        # results에는 propagate 했을 때의 각 op들이 가지는 tile shape에 대한 전체 정보 저장
                        results = self.backward_tile_propagation(output_node, tile_map, copy_tile_map, entire_common_tile, source_node, source_length, current_node_output_buffer_name)
                        
                        
                        # results에 대해서 shared memory usage, register usage를 확인해서
                        # 만약 capacity를 초과하면 fusion할 수 없도록 제한을 둔다.
                        
                        # 만약 valid한 mapping이 없다면 break
                        if results is None:
                            break
                        
                        
                        # 위의 valid한 mapping까지 찾게되면 이제서야 group에 넣는다.
                        # 지금까지 grouping한 것 중에 중복되는 node가 있는지 확인한다.
                        # 중복된게 있으면 group에 넣지 않는다.
                        for i in copy_tile_map:
                            if i not in group:
                                group.append(i)
                            else:
                                continue
                                    
                        # welder와 같이 fusion group의 node개수가 10개를 초과하면 fusion하지 않는다.
                        if len(group) > 10:
                            break
                        
                        # 실제 FusedSchedulerNode를 만들기 위한 알고리즘
                        creates_cycle_with_group = False
                        scheduler_node1 = tile_map[current_node][0]['node']
                        
                        # node1 = self.name_to_fused_node2[scheduler_node1.get_first_name()]
                    
                        
                        # 문제점이 fusion 할 때마다 fused nodes를 만드니까 conflict가 생길 수 있음
                        # 이부분은 한번 다시 생각해보자.
                        # visited 아닌지 아닌지 여부로 삽입여부를 확인하면 될 듯
                        # 이미 final_group에 grouping되어있는 node에 대해서는 remove가 불가능함.
                        # 나의 알고리즘으로는 재귀적으로 계속 group을 만들어가기 때문에 이전에 remove한 것을 또 한번 redudant하게 remove할 가능성이 생긴다.
                        # op0 -> op4에 대해서 하고 op0 -> op4 -> op 18, 20 etc.. 이런식으로 하기 때문에 이전에 op0, op4에 대해서는 수행하면 안됨. 즉, current_node가 이미 final_group안에 있으면 수행못하게 해야 함.
                        # print("#steps: ", current_node, possible_consumer_fusion_groups)
                        # print(group, final_group, final_fusion_groups)
                        for next_node in possible_consumer_fusion_groups:
                            if next_node == current_node:
                                continue
                            
                            node1 = self.name_to_fused_node2[scheduler_node1.get_first_name()]
                            scheduler_node2 = tile_map[next_node][0]['node']
                            node2 = self.name_to_fused_node2[scheduler_node2.get_first_name()]
                            # will_fusion_create_cycle은 퓨전 가능성을 내부적으로 가정하므로,
                            # 사이클이 하나라도 발견되면 즉시 루프 중단
                            # 그리고 해당 next node는 group에 넣지 않는다.
                            if self.will_fusion_create_cycle(node1, node2):
                                creates_cycle_with_group = True
                                break
                            
                            if not creates_cycle_with_group:
                                # PyTorch 처럼 너무 먼 거리의 node간에는 fusion 안하기
                                # if not self.are_long_distant_nodes(scheduler_node1, scheduler_node2):
                                    # next_node가 final group 안에 있으면 fusion 이미 있으므로 불가능
                                if not (next_node in final_group) :
                                    # 실제로 node간의 numel이 같은지 확인해야 함
                                    # if scheduler_node1.node.get_numel() == scheduler_node2.node.get_numel():
                                        # print(current_node, next_node,"True")
                                    # else:
                                        # print(current_node, next_node,"False")
                                    
                                    visited.add(next_node)
                                    final_group.append(next_node)
                                    queue.append(next_node)
                                    device = node1.get_device()
                                    node3 = self.get_backend(device).fuse(node1, node2)
                                    
                                    fused_nodes.remove(node1)
                                    fused_nodes.remove(node2)
                                    fused_nodes.add(node3)
                                    #op0와 op1이 만약 op0_1로 fused된 경우에 op0, 1을 op0_1로 판단해서 fusion을 계속하는 방식
                                    self.name_to_fused_node2.update(
                                        {n.get_name(): node3 for n in node3.get_nodes()}
                                    )
                        
                        
                        for i in group:
                            for name, tile in results.items():
                                if i in final_group and name in final_group:
                                    # 계속 초기화하고 다시 저장하는 형식
                                    # 결국 마지막으로 fusion grouping이 끝나는 곳의 결과가 result임
                                    # print("name-------", name)
                                    final_mapping_info[name] = []
                                    final_mapping_info[name] = tile
                                    
                    sorted_group = sorted(final_group, key=lambda x: int(x[2:]))
                    # final_fusion_groups.append(fusion_groups)                
                    final_fusion_groups.append(sorted_group)
                    
                    # 어떤 op끼리 fusion된 건지 알기 위함
                    fusion_groups = "_".join(str(item) for item in sorted_group)
                    # tile 정보를 넘겨주지 위함
                    entire_final_mapping_info[fusion_groups] = []
                    entire_final_mapping_info[fusion_groups] = final_mapping_info
                       
        # sorted_group = sorted(final_group, key=lambda x: int(x[2:]))
        # fusion_groups.append("_".join(sorted_group))
        
        fusedNodes = sorted(fused_nodes, key=lambda x: x.min_order)
        fusedNodes = self.topological_sort_schedule(fusedNodes)
        self.prune_redundant_deps(fusedNodes) 
        
        # print("+++++++++++++++++++++++", entire_final_mapping_info)
        # print("====================", fusedNodes)
        # print("-------------------------------",final_fusion_groups)
        
        return fusedNodes, final_fusion_groups
                                
    def reverse_propagation_from_source_node(self, source_node_name, mapping_results, output_buffer_name):
        # 여러 output nodes에서 수행된 propagation에서 교집합인 tile shape을 찾아서 한번에 저장하기 위함
        # 이 과정을 거치면 fusion group내의 op들이 가지는 모든 tile shape mapping 결과가 나오게 된다. 이론적으로
        fusion_grouping_tile_shape = {}
        source_node_tile = {}
        source_node_tile[source_node_name] = []
        # output nodes의 propagation 결과를 순회하면서 source node에 대한 교집합을 찾는다.
        # 여러 propagation 결과에서 source node에 해당하는 mapping 정보만을 가지고 output tile을 비교해서 교집합인 것만을 반환받는다.
        for key, mapping in mapping_results.items():
            # print("key, mapping--------",key, mapping)
            for op, tile in mapping.items():
                # print("op, tile-------", op, tile)
                if op == source_node_name:
                    source_node_tile[op].append(tile)
                    fusion_grouping_tile_shape[op] = []
                else:
                    fusion_grouping_tile_shape[op] = []
                    continue
        
        # print("source_node_tile--------------", source_node_tile)
        # source node에서의 교집합(output tile shape을 기준으로 교집합) => source node만 저장
        source_node_common_tile = self.collect_common_output_mappings_list_of_lists(source_node_tile)
        
        if not source_node_common_tile:
            return None
        
        # fusion_grouping_tile_shape에 저장
        fusion_grouping_tile_shape[source_node_name] = source_node_common_tile
        
        # source node -> child node로 하나씩 propagation 
        for key, mapping in mapping_results.items():
            parent_node_name = source_node_name
            
            for op, tile in mapping.items():
                if op == source_node_name:
                    continue
                elif tile[0]['parent_node'] == parent_node_name and not fusion_grouping_tile_shape[op] :
                    
                    results = self.intersection_parent_child(fusion_grouping_tile_shape[parent_node_name], tile, fusion_grouping_tile_shape[parent_node_name][0]['output_buf_name'])

                    if not results:
                        return None
                    
                    fusion_grouping_tile_shape[op] = results
                    
                    parent_node_name = op
                
        return fusion_grouping_tile_shape
    
    
    def comparing_input_input_tile_with_gridSize(self, node1, node2, output_buffer_name):
        # node1의 input tile과 node2의 output tile이 같은 것을 비교하면서 같은게 있으면 mapping 정보를 그대로 저장함.(node1은 consumer, node2는 producer)
        dedup = False
        sets_per_op = []
        
        
        for node_name, tiles in node1.tile_info.items():
            if not tiles:
                continue
            s = set()
            
            for t in tiles:
                in_k = tuple(t['input_tile'][output_buffer_name])
                grid_size = math.prod(tuple(t['grid_size']))
                s.add((in_k, grid_size))
            
            sets_per_op.append(s)
            
        for node_name, tiles in node2.tile_info.items():
            if not tiles :
                continue
            s = set()
            
            for t in tiles:
                in_k = tuple(t['input_tile'][output_buffer_name])
                grid_size = math.prod(tuple(t['grid_size']))
                s.add((in_k, grid_size))
            
            sets_per_op.append(s)
            
        common_tiles = set.intersection(*sets_per_op) if sets_per_op else set()
        
        
        if not common_tiles :
            return {}
        
        mapping_tile = [tile for (tile, grid) in common_tiles]
        mapping_grid = [grid for (tile, grid) in common_tiles]
        
        length = len(mapping_tile)
        
        # 먼저 같은 것들에 대해서 grouping을 다 하고 다시 grid_size를 보고 grouping 수행
        grouped1 = collections.OrderedDict()
        grouped2 = collections.OrderedDict()
        for node_name, tiles in node1.tile_info.items():
            if not tiles:
                grouped1[node_name] = []
                continue
            group = []
            seen = set()
            for t in tiles:
                in_k = tuple(t['input_tile'][output_buffer_name])
                grid_size = math.prod(tuple(t['grid_size']))
                
                for i in range(0, length):
                    if in_k == mapping_tile[i] and grid_size == mapping_grid[i]:
                        out_k = tuple(t['output_tile'])
                        key = (node_name, in_k, out_k)
                        if dedup and key in seen:
                            continue
                        seen.add(key)
                        group.append({
                            'output_buf_name' : t['output_buf_name'],
                            'input_tile' : t['input_tile'],
                            'output_tile' : t['output_tile'],
                            'grid_size' : t['grid_size'],
                            'parent_node' : t['parent_node'],
                            'sibilings' : t['sibilings'],
                            'reduction' : t['reduction']
                        })
            grouped1[node_name] = group
        
        for node_name, tiles in node2.tile_info.items():
            if not tiles:
                grouped2[node_name] = []
                continue
            group = []
            seen = set()
            for t in tiles:
                in_k = tuple(t['input_tile'][output_buffer_name])
                grid_size = math.prod(tuple(t['grid_size']))
                
                for i in range(0, length):
                    if in_k == mapping_tile[i] and grid_size == mapping_grid[i]:
                        out_k = tuple(t['output_tile'])
                        key = (node_name, in_k, out_k) 
                        if dedup and key in seen:
                           continue
                        seen.add(key)
                        group.append({
                           'output_buf_name' : t['output_buf_name'],
                           'input_tile' : t['input_tile'],
                           'output_tile' : t['output_tile'],
                           'grid_size' : t['grid_size'],
                           'parent_node' : t['parent_node'],
                           'sibilings' : t['sibilings'],
                           'reduction' : t['reduction']
                        })
            grouped2[node_name] = group
        
        # group을 순회하면서 다시 grid_size을 비교해서 grouped를 갱신한다.
        # 만약 broadcast 연산이 오게 되면 하나의 pass에 대해서 여러 경우 수가 나오게 된다.
        
        # node1.tile_info = grouped1
        # node2.tile_info = grouped2
        
        
        grouped2.update(grouped1)
        normalized = {}
        # 만약 valid한 group이 없어서 grouped1에 node하나에 대한 정보만 있으면 그냥 빈 normalized 반환
        if len(grouped2)==1:
            normalized = {}
        else:
            for node_name, tiles in grouped2.items():
                tiles_flat = self._flatten_tiles_if_needed(tiles)
                normalized[node_name] = tiles_flat

        return normalized
    
    def comparing_input_output_tile_with_gridSize(self, node1, node2, output_buffer_name):
        # node1의 input tile과 node2의 output tile이 같은 것을 비교하면서 같은게 있으면 mapping 정보를 그대로 저장함.(node1은 consumer, node2는 producer)
        dedup = False
        sets_per_op = []
        
        check = self.check_node1_node2_tile_dimension(node1, node2, output_buffer_name)
        
        for node_name, tiles in node1.items():
            if not tiles:
                continue
            s = set()
            
            for t in tiles:
                if check == 1:
                    in_k = tuple(t['input_tile'][output_buffer_name][1:])
                    grid_size = math.prod(tuple(t['grid_size']))
                    s.add((in_k, grid_size))
                else :
                    in_k = tuple(t['input_tile'][output_buffer_name])
                    grid_size = math.prod(tuple(t['grid_size']))
                    s.add((in_k, grid_size))
            
            sets_per_op.append(s)
            
        for node_name, tiles in node2.items():
            if not tiles :
                continue
            s = set()
            
            for t in tiles:
                if check == 2:
                    out_k = tuple(t['output_tile'][1:])
                    grid_size = math.prod(tuple(t['grid_size']))
                    s.add((out_k, grid_size))
                else : 
                    out_k = tuple(t['output_tile'])
                    grid_size = math.prod(tuple(t['grid_size']))
                    s.add((out_k, grid_size))
            
            sets_per_op.append(s)
            
        common_tiles = set.intersection(*sets_per_op) if sets_per_op else set()
        
        
        if not common_tiles :
            return {}
        
        mapping_tile = [tile for (tile, grid) in common_tiles]
        mapping_grid = [grid for (tile, grid) in common_tiles]
        
        length = len(mapping_tile)
        
        # 먼저 같은 것들에 대해서 grouping을 다 하고 다시 grid_size를 보고 grouping 수행
        grouped1 = collections.OrderedDict()
        grouped2 = collections.OrderedDict()
        for node_name, tiles in node1.items():
            if not tiles:
                grouped1[node_name] = []
                continue
            group = []
            seen = set()
            for t in tiles:
                
                if check == 1:
                    in_k = tuple(t['input_tile'][output_buffer_name][1:])
                else:
                    in_k = tuple(t['input_tile'][output_buffer_name])
                
                grid_size = math.prod(tuple(t['grid_size']))
                
                for i in range(0, length):
                    if in_k == mapping_tile[i] and grid_size == mapping_grid[i]:
                        out_k = tuple(t['output_tile'])
                        key = (node_name, in_k, out_k)
                        if dedup and key in seen:
                            continue
                        seen.add(key)
                        group.append({
                            'output_buf_name' : t['output_buf_name'],
                            'input_tile' : t['input_tile'],
                            'output_tile' : t['output_tile'],
                            'grid_size' : t['grid_size'],
                            'parent_node' : t['parent_node'],
                            'sibilings' : t['sibilings'],
                            'reduction' : t['reduction'],
                            'same_buf_name' : output_buffer_name,
                        })
            grouped1[node_name] = group
        
        for node_name, tiles in node2.items():
            if not tiles:
                grouped2[node_name] = []
                continue
            group = []
            seen = set()
            for t in tiles:
                if check == 2: 
                    out_k = tuple(t['output_tile'][1:])
                else:
                    out_k = tuple(t['output_tile'])
                grid_size = math.prod(tuple(t['grid_size']))
                
                for i in range(0, length):
                    if out_k == mapping_tile[i] and grid_size == mapping_grid[i]:
                        # in_k = tuple(t['input_tile'])
                        
                        if t['input_tile'] is None:
                            in_k = None
                            input_tile = None
                            
                        else:
                            in_k = tuple(t['input_tile'])
                            input_tile = t['input_tile']
                        
                        key = (node_name, in_k, out_k) 
                        if dedup and key in seen:
                           continue
                        seen.add(key)
                        group.append({
                           'output_buf_name' : t['output_buf_name'],
                           'input_tile' : input_tile,
                           'output_tile' : t['output_tile'],
                           'grid_size' : t['grid_size'],
                           'parent_node' : t['parent_node'],
                           'sibilings' : t['sibilings'],
                           'reduction' : t['reduction'],
                           'same_buf_name' : output_buffer_name,
                        })
            grouped2[node_name] = group
        
        # group을 순회하면서 다시 grid_size을 비교해서 grouped를 갱신한다.
        # 만약 broadcast 연산이 오게 되면 하나의 pass에 대해서 여러 경우 수가 나오게 된다.
        grouped2.update(grouped1)
        normalized = {}
        # 만약 valid한 group이 없어서 grouped1에 node하나에 대한 정보만 있으면 그냥 빈 normalized 반환
        if len(grouped2)==1:
            normalized = {}
        else:
            for node_name, tiles in grouped2.items():
                tiles_flat = self._flatten_tiles_if_needed(tiles)
                normalized[node_name] = tiles_flat

        return normalized
    
    #for output_output
    def check_node1_node2_tile_dimension(self, node1, node2, output_buffer_name):
        # node1과 node2의 dimension을 비교해서 만약 dimension의 크기가 다른데 첫번째 차원의 크기가 1이면 제거하고 비교한다.
        for node_name, tiles in node1.items():
            for node_name2, tiles2 in node2.items():
                if len(tiles[0]['input_tile'][output_buffer_name]) == len(tiles2[0]['output_tile']):
                    return 0
                elif len(tiles[0]['input_tile'][output_buffer_name]) > len(tiles2[0]['output_tile']):
                    if tiles[0]['input_tile'][output_buffer_name][0] == 1:
                        return 1
                else :
                    if tiles2[0]['output_tile'][0] == 1:
                        return 2

    #for input_input
    def check_node1_node2_tile_dimension2(self, node1, node2, output_buffer_name):
        # node1과 node2의 dimension을 비교해서 만약 dimension의 크기가 다른데 첫번째 차원의 크기가 1이면 제거하고 비교한다.
        for node_name, tiles in node1.items():
            for node_name2, tiles2 in node2.items():
                if len(tiles[0]['input_tile'][output_buffer_name]) == len(tiles2[0]['input_tile'][output_buffer_name]):
                    return 0
                elif len(tiles[0]['input_tile'][output_buffer_name]) > len(tiles2[0]['input_tile'][output_buffer_name]):
                    if tiles[0]['input_tile'][output_buffer_name][0] == 1:
                        return 1
                else :
                    if tiles2[0]['input_tile'][output_buffer_name][0] == 1:
                        return 2
    
    def comparing_input_output_tile(self, node1_name, node2_name, node1, node2, output_buffer_name):
        # node1의 input tile과 node2의 output tile이 같은 것을 비교하면서 같은게 있으면 mapping 정보를 그대로 저장함.(node1은 consumer, node2는 producer)
       
        keys1 = set()
        for tiles in node1:
            if not tiles: 
                continue
            
            keys1.add(tuple(tiles['input_tile'][output_buffer_name])) 
        
        keys2 = set()
        for tiles in node2:
            if not tiles:
                continue
            keys2.add(tuple(tiles['output_tile']))
            
        common_tiles = keys1 & keys2
        
        if not common_tiles:
            print("no common_tile shape")
            return {}
    
        group1_list = []
        for t1 in node1:
            key = tuple(t1['input_tile'][output_buffer_name])
            if key in common_tiles:
                group1_list.append({
                            'output_buf_name' : t1['output_buf_name'],
                            'input_tile' : t1['input_tile'],
                            'output_tile' : t1['output_tile'],
                            'grid_size' : t1['grid_size'],
                            'reduction' : t1['reduction'],
                            'same_buf_name' : output_buffer_name,
                            'type' : 'vertical_fusion',
                            'reduction_list': t1['reduction_list']
                            })
        
        group2_list = []
        for t2 in node2:
            key = tuple(t2['output_tile'])
            if key in common_tiles:
                group2_list.append({
                            'output_buf_name' : t2['output_buf_name'],
                            'input_tile' : t2['input_tile'],
                            'output_tile' : t2['output_tile'],
                            'grid_size' : t2['grid_size'],
                            'reduction' : t2['reduction'],
                            'same_buf_name' : output_buffer_name,
                            'type' : 'vertical_fusion',
                            'reduction_list': t2['reduction_list']
                            })

        if not group1_list or not group2_list:
            return {}
        
        result = {
            node1_name: group1_list,
            node2_name: group2_list
        }

        return result
    
    def comparing_input_input_tile(self, node1_name, node2_name, node1, node2, output_buffer_name):
        keys1 = set()
        for tiles in node1:
            if not tiles: 
                continue
            keys1.add(tuple(tiles['input_tile'][output_buffer_name])) 
        
        keys2 = set()
        for tiles in node2:
            if not tiles:
                continue
            keys2.add(tuple(tiles['input_tile'][output_buffer_name]))
            
        common_tiles = keys1 & keys2
        
        if not common_tiles:
            print("no common_tile shape")
            return {}

        group1_list = []
        for t1 in node1:
            key = tuple(t1['input_tile'][output_buffer_name])
            if key in common_tiles:
                group1_list.append({
                            'output_buf_name' : t1['output_buf_name'],
                            'input_tile' : t1['input_tile'],
                            'output_tile' : t1['output_tile'],
                            'grid_size' : t1['grid_size'],
                            'reduction' : t1['reduction'],
                            'same_buf_name' : output_buffer_name,
                            'type' : 'horizontal_fusion',
                            'reduction_list': t1['reduction_list']
                            })
        
        group2_list = []
        for t2 in node2:
            key = tuple(t2['input_tile'][output_buffer_name])
            if key in common_tiles:
                group2_list.append({
                            'output_buf_name' : t2['output_buf_name'],
                            'input_tile' : t2['input_tile'],
                            'output_tile' : t2['output_tile'],
                            'grid_size' : t2['grid_size'],
                            'reduction' : t2['reduction'],
                            'same_buf_name' : output_buffer_name,
                            'type' : 'horizontal_fusion',
                            'reduction_list': t2['reduction_list']
                            })

        if not group1_list or not group2_list:
            return {}
        
        result = {
            node1_name: group1_list,
            node2_name: group2_list
        }

        return result
        
    
    # 모든 output node를 source node까지 propagate 하는 과정을 수행하는 알고리즘
    def backward_tile_propagation(self, output_node, tile_map, copy_tile_map, entire_common_tile, source_node, source_length ,output_buffer_name):
        
        if not copy_tile_map :
            return {}
        output_propagation_mappings = {}
        for output in output_node:
            
            out = output_buffer_name
            queue = collections.deque()
            mapping_results={}
            queue.append(output)
            
            visited = set()
            result = defaultdict(set)
            final_mapping_results = {}
            middle_mapping_results = []
           
            # 하나의 output_node에 대해서 parent까지 propagate
            while queue :
                current_node = queue.popleft()
                
                # 현재 노드에 대한 input, ouput tile mapping 정보 저장
                # 처음 output node에서 시작할 때는 copy_tile_map에서 가져옴.
                if current_node == output:
                    current_node_tile_info = {}
                    current_node_tile_info[current_node] = entire_common_tile[current_node][0]
                    
                # 두번이상 반복될 때는 이전에 만든 mapping_results에서 정보를 가져와서 교집합을 구한다.
                # 계속 propagate하는 과정을 위해서
                else:
                    current_node_tile_info = {}
                    current_node_tile_info[current_node] = mapping_results[current_node][current_node]
                    
                
                # 현재 노드의 parent node의 input, output tile mapping 정보 저장         
                # parent node가 여러개가 될 수 있다는 가정하에 로직을 수정하자.       
                parent_node = entire_common_tile[current_node][0][0]['parent_node']
                
                # parent_node가 None이면 끝남(이미 이전에 parent까지의 propagation이 끝남)
                if parent_node is None:
                    #mapping_results에는 parent_node를 기준으로 tile을 저장한다.
                    break
                else:
                    
                    queue.append(parent_node)
                    
                    # 이전의 parent node info는 삭제하고 direct parent node에 대한 정보만 저장
                    parent_node_tile_info = {}
                    parent_node_tile_info[parent_node] = entire_common_tile[parent_node][0]

                    # 전파될 때 소비되는 output buffer는 parent node를 기준이기 때문에 depth마다 update해야 함.
                    out = entire_common_tile[parent_node][0][0]['output_buf_name']
                    
                    mapping_results[parent_node] = []
                    # input, output, grid size를 모두 비교해서 valid한 mapping을 저장한다.
                    results = self.comparing_input_output_tile_with_gridSize(current_node_tile_info, parent_node_tile_info, out)
                    
                    # 만약 mapping 결과가 하나라도 없다면 종료
                    # if all(v for v in results.values()):
                    #     return None
                    
                    if not results:
                        return None
                    #mapping_results에는 parent_node를 기준으로 tile을 저장한다.
                    mapping_results[parent_node] = results
            
            # 위에서 output하나에 대해서 propagate이 끝나면 각 op가 가지는 tile shape이 중복되어서 들어가진다.
            
            # 아래는 하나씩 들어가도록 저장하는 것을 수행한다.
            # 여기에서 의문이 과연 밑에서부터 propagate했을 때 가장 아래 level의 tile shape은 update되는 상황은 없는가?
            # 만약 이런 상황을 모두 가정해야 한다면 위에서부터 다시 같은지를 확인해야 한다.
            # 그런데 뭔가 엄청 비효율적인 것 같은데 이 방법밖에 없는 것 같기도 하고 좀더 고민해봐야 할 것 같다.
           
            middle_mapping_results.append(mapping_results)
            
            # 이 과정에서뷰터 하나의 output에 대한 중복없는 propagation 결과를 저장해야 함.
            # parent에서부터 update를 수행해야 함.
            depth = 0
            # 처음부터 리스트에 엄청 여러 depth가 있다고 가정하고 해야 함.
            for i in middle_mapping_results:
                for key, value in reversed(list(i.items())):
                    # 다음 level로 넘어갔을 때 output buffer name이 달라져야 한다.
                    for op, tile in value.items():
                        # 이미 final_mapping_results에 결과가 있으면 skip
                        if depth == 0:
                            final_mapping_results[op] = []
                            final_mapping_results[op] = tile
                        else:
                            if op in final_mapping_results:
                                # #parent_node의 output_buffer를 갱신해줘야 함.
                                # out2 = final_mapping_results[op][0]['parent_node']
                                continue
                            else:
                                # key는 parent를 의미한다.
                                parent_tile = final_mapping_results[key]
                                # 해당 분기문을 통과한다는 것은 child tile을 의미하기 때문에 그대로 tile 저장
                                child_tile = tile
                                
                                # 여기에서 input, output tile을 비교해서 child tile mapping information update
                                intersection_result = self.intersection_parent_child(parent_tile, child_tile, parent_tile[0]['output_buf_name'])
                                if not intersection_result :
                                    return None
                                final_mapping_results[op] = []
                                final_mapping_results[op] = intersection_result
                    
                    depth+=1                                        
            
            # 각 output node 별로 propagation한 결과를 저장
            # parent -> child 순으로 저장되어있음
            output_propagation_mappings[output] = []
            output_propagation_mappings[output] = final_mapping_results
                        
        
        # 위의 final_mapping_results의 결과들을 순회하면서 같은 이름의 node를 가진 것을 기준으로 같은 tile shape을 가지는 교집합만을 다시 final_mapping_results에 저장한다.
        # 위와 비슷하게 공통된 것 찾고 reverse propagation 수행(source node name을 argument로 넘겨준다.)
        
        intersection = self.reverse_propagation_from_source_node(source_node[source_length], output_propagation_mappings, output_buffer_name)    
        
    
        
        return intersection
    
    #parent tile의 output tile과 비교해서 같은 input tile을 가지는 child tile만을 반환한다.
    def intersection_parent_child(self, parent_tile, child_tile, output_buffer_name):
        dedup = False
        sets_per_op = []
        
        check = self.check_node1_node2_tile_dimension3(child_tile, parent_tile, output_buffer_name)
        
        s = set()
        for tiles in child_tile:
            if not tiles:
                continue
            
            if check == 1:
                in_k = tuple(tiles['input_tile'][output_buffer_name][1:])
                grid_size = math.prod(tuple(tiles['grid_size']))
                s.add((in_k, grid_size))
            else :
                in_k = tuple(tiles['input_tile'][output_buffer_name])
                grid_size = math.prod(tuple(tiles['grid_size']))
                s.add((in_k, grid_size))
            sets_per_op.append(s)
        
        s = set()
        for tiles in parent_tile:
            if not tiles :
                continue
            
            if check == 2:
                out_k = tuple(tiles['output_tile'][1:])
                grid_size = math.prod(tuple(tiles['grid_size']))
                s.add((out_k, grid_size))
            else : 
                out_k = tuple(tiles['output_tile'])
                grid_size = math.prod(tuple(tiles['grid_size']))
                s.add((out_k, grid_size))
            
            sets_per_op.append(s)
            
        common_tiles = set.intersection(*sets_per_op) if sets_per_op else set()
        
        # 먼저 같은 것들에 대해서 grouping을 다 하고 다시 grid_size를 보고 grouping 수행
        # grouped_child = collections.OrderedDict()
        if not common_tiles :
            return {}
        
        mapping_tile = [tile for (tile, grid) in common_tiles]
        mapping_grid = [grid for (tile, grid) in common_tiles]
        
        length = len(mapping_tile)
        
        
        group = []
        seen = set()
        for tiles in child_tile:
            if not tiles:
                # grouped_child[node_name] = []
                continue
            if check == 1:
                in_k = tuple(tiles['input_tile'][output_buffer_name][1:])
            else:
                in_k = tuple(tiles['input_tile'][output_buffer_name])

            for i in range(0, length):
                if in_k == mapping_tile[i] and grid_size == mapping_grid[i]:
                    out_k = tuple(tiles['output_tile'])
                    key = (in_k, out_k)
                    if dedup and key in seen:
                        continue
                    seen.add(key)
                    
                    group.append({
                        'output_buf_name' : tiles['output_buf_name'],
                        'input_tile' : tiles['input_tile'],
                        'output_tile' : tiles['output_tile'],
                        'grid_size' : tiles['grid_size'],
                        'parent_node' : tiles['parent_node'],
                        'sibilings' : tiles['sibilings'],
                        'reduction' : tiles['reduction']
                    })
            # grouped1[node_name] = group

        #child info만 넘겨준다.
        return group
    
    def calculate_grid_size(self, output_tile, output_layout):
        
        if output_tile is None:
            return None
        else :
            # grid_size = [int((l + t -1) / t) for l, t in zip(output_layout, output_tile['candidates'])]
            grid_size = [int((l + t -1) / t) for l, t in zip(output_layout, output_tile)]
    
        return grid_size
    
    def _flatten_tiles_if_needed(self, tiles):
        """
        tiles가 [[dict,...], [dict,...]] 처럼 1레벨 더 중첩되어 들어오는 경우 flatten 처리.
        일반적인 [dict, dict, ...]이면 그대로 반환.
        """
        if not tiles:
            return []
        # detect nested list-of-lists (first element is a list)
        if isinstance(tiles[0], list):
            flat = []
            for sub in tiles:
                if sub:
                    flat.extend(sub)
            return flat
        return tiles            
    
    def collect_common_output_mappings_list_of_lists(self, copy_tile_map):   
        dedup = False
        if not copy_tile_map:
            return {}
        
        normalized = {}
        for node_name, tiles in copy_tile_map.items():
            tiles_flat = self._flatten_tiles_if_needed(tiles)
            normalized[node_name] = tiles_flat
        
        # 1) 각 op마다 존재하는 output_tile 키들의 집합 만들기
        sets_per_op = []
        for node_name, tiles in normalized.items():
            if not tiles:
                continue
            s = set()
            
            for t in tiles:
                out_k = tuple(t['output_tile'])
                s.add(out_k)
            sets_per_op.append(s)

        # 2) 모든 op의 교집합 -> 공통 input 키들
        common_inputs = set.intersection(*sets_per_op) if sets_per_op else set()
        
        # 3) common_inputs에 해당하는 매핑들을 수집
        grouped = []
        for node_name, tiles in normalized.items():
            if not tiles:
                # grouped[node_name] = []
                grouped = []
                continue
            group = []
            seen = set()
            for t in tiles:
                out_k = tuple(t['output_tile'])
                if out_k in common_inputs:
                    if t['input_tile'] is None:
                        in_k = None
                        input_tile = None
                    else:
                        in_k = tuple(t['input_tile'])
                        input_tile = t['input_tile']
                    key = (node_name, in_k, out_k)
                    if dedup and key in seen:
                        continue
                    seen.add(key)
                    
                    group.append({
                        'output_buf_name' : t['output_buf_name'],
                        'input_tile' : input_tile,
                        'output_tile' : t['output_tile'],
                        'grid_size' : t['grid_size'],
                        'parent_node' : t['parent_node'],
                        'sibilings' : t['sibilings'],
                        'reduction' : t['reduction']
                    })
            grouped = group

        return grouped
        
    
    def collect_common_input_mappings_list_of_lists(self, copy_tile_map, output_buffer_name):   
        dedup = False
        if not copy_tile_map:
            return {}
        
        normalized = {}
        for node_name, tiles in copy_tile_map.items():
            tiles_flat = self._flatten_tiles_if_needed(tiles)
            normalized[node_name] = tiles_flat
            
        # 1) 각 op마다 존재하는 input_tile 키들의 집합 만들기
        sets_per_op = []
        for node_name, tiles in normalized.items():
            if not tiles:
                continue
            s = set()
            
            for t in tiles:
                in_k = tuple(t['input_tile'][output_buffer_name])
                s.add(in_k)
            sets_per_op.append(s)

        # 2) 모든 op의 교집합 -> 공통 input 키들
        common_inputs = set.intersection(*sets_per_op) if sets_per_op else set()
        
        # 3) common_inputs에 해당하는 매핑들을 수집
        grouped: Dict[str, List[Dict[str, Any]]] = collections.OrderedDict()
        for node_name, tiles in normalized.items():
            if not tiles:
                grouped[node_name] = []
                continue
            group = []
            seen = set()
            for t in tiles:
                in_k = tuple(t['input_tile'][output_buffer_name])
                if in_k in common_inputs:
                    out_k = tuple(t['output_tile'])
                    key = (node_name, in_k, out_k)
                    if dedup and key in seen:
                        continue
                    seen.add(key)
                    
                    group.append({
                        'output_buf_name' : t['output_buf_name'],
                        'input_tile' : t['input_tile'],
                        'output_tile' : t['output_tile'],
                        'grid_size' : t['grid_size'],
                        'parent_node' : t['parent_node'],
                        'sibilings' : t['sibilings'],
                        'reduction' : t['reduction']
                    })
            grouped[node_name] = group

        return grouped
    
    def collect_common_output_tile_shapes(self, copy_tile_map):   
        dedup = False
        if not copy_tile_map:
            return {}
        
        normalized = {}
        for node_name, tiles in copy_tile_map.items():
            tiles_flat = self._flatten_tiles_if_needed(tiles)
            normalized[node_name] = tiles_flat
            
        # 1) 각 op마다 존재하는 output_tile 키들의 집합 만들기
        sets_per_op = []
        for node_name, tiles in normalized.items():
            if not tiles:
                continue
            s = set()
            
            for t in tiles:
                in_k = tuple(t['output_tile'])
                s.add(in_k)
            sets_per_op.append(s)

        # 2) 모든 op의 교집합 -> 공통 output만 찾아내기
        common_outputs = set.intersection(*sets_per_op) if sets_per_op else set()
        
        return common_outputs
    
    
#########################################################################################
#########################################################################################
    
    
    
    def get_donated_buffers(self) -> dict[str, SchedulerDonatedBuffer]:
        name_to_donated_buf = {}
        for name in V.graph.graph_inputs_original:
            if isinstance(V.graph.graph_inputs_original[name], ir.DonatedBuffer):
                name_to_donated_buf[name] = SchedulerDonatedBuffer(
                    self,
                    V.graph.graph_inputs_original[name],
                    defining_op=None,
                )
        return name_to_donated_buf

    @property
    def current_device(self) -> Optional[torch.device]:
        return V.graph.current_device

    @current_device.setter
    def current_device(self, device: Optional[torch.device]) -> None:
        V.graph.current_device = device

    def debug_draw_graph(self) -> None:
        """Generate an image of the graph for debugging"""
        if os.environ.get("INDUCTOR_WRITE_SCHEDULER_GRAPH", None) == "1":
            from .debug import draw_buffers

            draw_buffers(self.nodes, print_graph=True)

    def debug_print_nodes(self, label: str) -> None:
        if log.isEnabledFor(logging.INFO):
            log.info("%s:", label)
            for node in self.nodes:
                node.log_details()

    def create_scheduler_node(self, node: ir.Operation) -> BaseSchedulerNode:
        assert node.get_origins() is not None, (
            "All nodes passed to scheduling must have an origin"
        )
        if node.is_no_op():
            return NopKernelSchedulerNode(self, node)
        elif isinstance(node, (ir.ComputedBuffer, ir.TemplateBuffer)):
            return SchedulerNode(self, node)
        elif isinstance(node, ir.ExternKernel):
            return ExternKernelSchedulerNode(self, node)
        else:
            raise NotImplementedError(node)

    def create_foreach_nodes(self) -> None:
        removed_node_names: OrderedSet[str] = OrderedSet()
        fe_nodes = []
        kept_node_names = self.name_to_fused_node.keys()

        for names in V.graph.lists.values():
            names = [
                name
                for name in names
                if name in kept_node_names
                and not isinstance(self.name_to_node[name], NopKernelSchedulerNode)
            ]
            if not names:
                # All nodes eliminated
                continue

            removed_node_names.update(names)
            snodes = [self.name_to_node[name] for name in names]

            enable_autotune = config.combo_kernels_autotune > 1
            fe_node = ForeachKernelSchedulerNode(
                self,
                snodes,
                use_custom_partition_algo=False,
                enable_autotune=enable_autotune,
            )

            fe_nodes.append(fe_node)

            for name in names:
                self.name_to_fused_node[name] = fe_node

        self.nodes = [
            node for node in self.nodes if node.get_name() not in removed_node_names
        ] + list(fe_nodes)

    def compute_dependencies(self) -> None:
        """
        Create dependency edges between nodes, handling aliasing and
        mutation properly.
        """

        T = TypeVar("T")

        class DedupList(Generic[T]):
            """
            This data structure behaves like a list except it makes sure the
            elements remain unique.
            Normally one could use a OrderedSet/dict for this purpose however
            the list in question gets elements appended as it is being
            iterated over which means that we need to keep the list
            semantics.
            """

            def __init__(
                self,
                items: Optional[list[T]] = None,
                membership: Optional[OrderedSet[T]] = None,
            ) -> None:
                self.items = items or []
                self.membership = membership or OrderedSet()

            def append(self, node_user: T) -> None:
                if node_user in self.membership:
                    return
                self.items.append(node_user)
                self.membership.add(node_user)

            def __add__(self, other: DedupList[T]) -> DedupList[T]:
                new_membership = OrderedSet.union(self.membership, other.membership)
                new_items = self.items + [
                    x for x in other.items if x not in self.membership
                ]
                return DedupList(new_items, new_membership)

        name_to_users: defaultdict[str, DedupList[NodeUser]] = collections.defaultdict(
            DedupList
        )

        # handle aliasing by using python aliasing in name_to_users
        # if foo aliases bar then we will make name_to_users["foo"] point
        # to the same python list as name_to_users["bar"]
        for node in self.nodes:
            for buf1 in node.get_outputs():
                buf1_name = buf1.get_name()
                for buf2_name in buf1.get_aliases():
                    if buf1_name in name_to_users and buf2_name in name_to_users:
                        # merge the two
                        list1 = name_to_users[buf1_name]
                        list2 = name_to_users[buf2_name]
                        combined = list1 + list2
                        for key in name_to_users.keys():
                            if (
                                name_to_users[key] is list1
                                or name_to_users[key] is list2
                            ):
                                name_to_users[key] = combined
                    elif buf1_name in name_to_users:
                        name_to_users[buf2_name] = name_to_users[buf1_name]
                    else:
                        name_to_users[buf1_name] = name_to_users[buf2_name]

        def rename(n: str) -> str:
            if n in self.mutation_renames:
                return rename(self.mutation_renames[n])
            return n

        def add_user(
            used_by_name: str,
            user_node: Union[BaseSchedulerNode, OutputNode],
            can_inplace: bool = False,
            is_weak: bool = False,
        ) -> None:
            name_to_users[rename(used_by_name)].append(
                NodeUser(user_node, can_inplace, is_weak)
            )

        unbacked_symbol_to_origin_node: dict[sympy.Symbol, Optional[str]] = {}

        # NB: None means that the dependency is on an input.  Don't actually
        # generate a dependency because if we do, Inductor will start trying
        # to free the unbacked int but that's pointless
        for name, val in V.graph.graph_inputs.items():
            if isinstance(val, sympy.Expr):
                for fs in val.free_symbols:
                    unbacked_symbol_to_origin_node[fs] = None
            elif isinstance(val, ir.TensorBox):
                # We also need to add symbols from input size as well because
                # AOTI doesn't lift the unbacked symints to inputs
                sym_size = [s for s in val.get_size() if isinstance(s, sympy.Expr)]
                for s in sym_size:
                    for fs in s.free_symbols:
                        unbacked_symbol_to_origin_node[fs] = None

        for node in self.nodes:
            log.debug("scheduling %s", node.node)

            # unbacked symbols don't follow ordinary buffer dependencies, so
            # we track their def/uses separately
            assert node.node is not None
            unbacked_symbol_defs = sorted(
                node.node.get_unbacked_symbol_defs(), key=lambda x: x.name
            )
            for s in unbacked_symbol_defs:
                assert isinstance(s, sympy.Symbol)
                # Pick the first definer as canonical.  There may be multiple
                # because if a MultiOutputLayout buffer propagates an unbacked
                # symint to multiple outputs, they will all claim to def it.
                if s not in unbacked_symbol_to_origin_node:
                    unbacked_symbol_to_origin_node[s] = node.get_name()

            unbacked_symbol_uses = sorted(
                node.node.get_free_symbol_uses(unbacked_only=True), key=lambda x: x.name
            )
            # if a kernel takes unbacked symints, register dependencies
            for s in unbacked_symbol_uses:
                assert s in unbacked_symbol_to_origin_node, (
                    f"{s} not in {unbacked_symbol_to_origin_node}"
                )
                if (r := unbacked_symbol_to_origin_node[s]) is not None:
                    for buf in self.name_to_node[r].get_outputs():
                        node.add_fake_dep(StarDep(buf.get_name()))

            if (
                len(node.read_writes.writes) == 1
                and (dep := next(iter(node.read_writes.writes)))
                and isinstance(dep, MemoryDep)
            ):
                node_mode = dep.mode
            else:
                node_mode = None

            # Handle output mutations
            for buf in node.get_outputs():
                # a node will mutate either 0 or 1 buffers
                assert len(buf.get_mutations()) <= 1
                for alt_name in buf.get_mutations():
                    alt_name = rename(alt_name)
                    # this node must run after the prior writer
                    add_user(alt_name, node)
                    node.add_fake_dep(StarDep(alt_name, mode=node_mode))
                    for user in name_to_users[alt_name].items:
                        if user.get_name() == node.get_name():
                            continue

                        assert isinstance(user.node, BaseSchedulerNode)
                        for other_name in user.node.get_buffer_names():
                            # this node must run after all prior readers
                            other_name = rename(other_name)
                            node.add_fake_dep(
                                WeakDep(other_name, mutating_buf=buf.get_name())
                            )
                            add_user(other_name, node, is_weak=True)

            # add normal non-mutation dependencies
            for read in node.read_writes.reads:
                if not isinstance(read, WeakDep):
                    add_user(read.name, node, node.can_inplace(read))

            node.update_mutated_names(self.mutation_renames)

            # update our renaming scheme for the next iteration
            for buf in node.get_outputs():
                for alt_name in buf.get_mutations():
                    self.mutation_renames[rename(alt_name)] = buf.get_name()
                    self.mutation_renames[alt_name] = buf.get_name()
                    self.mutation_real_name[buf.get_name()] = (
                        self.mutation_real_name.get(alt_name, alt_name)
                    )

        # make sure outputs aren't dead-code-eliminated
        for buf_name in V.graph.get_output_names():
            log.debug("scheduling output %s", buf_name)
            add_user(buf_name, OutputNode(StarDep(buf_name)))

        # make sure unbacked symints aren't dead-code-eliminated
        for out in V.graph.graph_outputs:
            for s in out.get_free_symbol_uses(unbacked_only=True):
                assert s in unbacked_symbol_to_origin_node, (
                    f"{s} not in {unbacked_symbol_to_origin_node.keys()}"
                )
                if r := unbacked_symbol_to_origin_node[s]:
                    for buf_name in self.name_to_node[r].get_buffer_names():
                        log.debug(
                            "scheduling output %s for unbacked symint %s", buf_name, s
                        )
                        add_user(buf_name, OutputNode(StarDep(buf_name)))

        # make sure input mutation isn't dead-code-eliminated
        for name in self.mutation_renames:
            if name in V.graph.graph_inputs:
                add_user(name, OutputNode(StarDep(name)))
                V.graph.mutated_inputs.add(name)
            elif name in V.graph.constants:
                # In AOTI, module parameters and buffers are not lifted as graph inputs
                add_user(name, OutputNode(StarDep(name)))

        inp_names = {
            name: index for index, name in enumerate(V.graph.graph_inputs.keys())
        }
        V.graph.mutated_input_idxs = [
            inp_names[name] for name in V.graph.mutated_inputs
        ]

        # copy users information onto the nodes
        for node in self.nodes:
            for buf in node.get_outputs():
                buf.set_users(name_to_users[buf.get_name()].items)

        for name in self.name_to_donated_buffer:
            self.name_to_donated_buffer[name].set_users(name_to_users[name].items)

    def dead_node_elimination(self) -> None:
        """
        Remove any nodes without users
        """
        # self.nodes is in topological order, so by iterating in reverse order
        # we have visited (and potentially removed) all users before visiting a
        # given node.
        updated_nodes = []
        for node in reversed(self.nodes):

            def can_eliminate_user(user: NodeUser) -> bool:
                return user.is_weak or user.get_name() in V.graph.removed_operations

            active_buffers = False
            for buf in node.get_outputs():
                can_eliminate = all(can_eliminate_user(u) for u in buf.users)
                if can_eliminate:
                    log.debug("removed dead buffer: %s", buf.get_name())
                    V.graph.removed_buffers.add(buf.get_name())
                else:
                    active_buffers = True

            can_eliminate = not node.has_side_effects() and not active_buffers

            if not can_eliminate:
                updated_nodes.append(node)
            else:
                # dead code
                log.debug("removed dead operation: %s", node.get_name())
                V.graph.removed_operations.add(node.get_name())
                for read in node.read_writes.reads:
                    if read.name in self.name_to_buf:
                        users = self.name_to_buf[read.name].users
                        self.name_to_buf[read.name].users = [
                            u for u in users if u.node.get_name() != node.get_name()
                        ]
        self.nodes = list(reversed(updated_nodes))

        # Prune any WeakDeps no longer needed
        for node in self.nodes:
            node.prune_weak_deps()

    def topological_sort_schedule(
        self, nodes: list[BaseSchedulerNode]
    ) -> list[BaseSchedulerNode]:
        """
        Ensure nodes is in topologically sorted order
        """
        seen = OrderedSet[BaseSchedulerNode]()
        name_to_node: dict[str, BaseSchedulerNode] = dict()
        result: list[BaseSchedulerNode] = []

        def visit(n: BaseSchedulerNode) -> None:
            if n not in seen:
                seen.add(n)
                for dep in sorted(n.unmet_dependencies, key=lambda d: d.name):
                    # We only care about doing toposort within `nodes`
                    if dep.name not in name_to_node:
                        continue
                    visit(name_to_node[dep.name])
                result.append(n)

        for node in nodes:
            for name in node.get_buffer_names():
                name_to_node[name] = node
        for node in nodes:
            visit(node)
        return result

    def _get_unmet_dep_nodes(self, snode: BaseSchedulerNode) -> list[BaseSchedulerNode]:
        unmet_deps: OrderedSet[str] = OrderedSet()
        if isinstance(
            snode,
            (
                SchedulerNode,
                ExternKernelSchedulerNode,
                NopKernelSchedulerNode,
                FusedSchedulerNode,
            ),
        ):
            for dep in snode.unmet_dependencies:
                unmet_deps.add(dep.name)
        else:
            raise RuntimeError(
                f"get_unmet_dep_nodes is not implemented for {type(snode)}."
            )
        unmet_dep_ops = (self.name_to_buf[dep].defining_op_name() for dep in unmet_deps)
        return list(OrderedSet(self.name_to_fused_node[n] for n in unmet_dep_ops))

    def _topological_sort_nodes(self) -> list[list[BaseSchedulerNode]]:
        """
        Sort nodes by their topological order, return a list of node lists.
        """
        order = []
        nodes = dict.fromkeys(self.nodes, 0)
        children: dict[Any, Any] = {}
        for node in self.nodes:
            deps = self._get_unmet_dep_nodes(node)
            nodes[node] = len(deps)
            for dep in deps:
                c = children.get(dep, [])
                c.append(node)
                children[dep] = c

        zero_deg_nodes = [n for n, v in nodes.items() if v == 0]
        while zero_deg_nodes:
            order.append(zero_deg_nodes)
            for n in zero_deg_nodes:
                for user in children.get(n, []):
                    nodes[user] -= 1
                nodes.pop(n)
            zero_deg_nodes = [n for n, v in nodes.items() if v == 0]
        assert not nodes, "Topological sort failed!"
        return order

    def compute_ancestors(self) -> None:
        """
        Populate each node.ancestors
        """
        # note self.nodes is topologically sorted
        name_to_ancestors: dict[str, OrderedSet[str]] = {}
        for node in self.nodes:
            ancestors: OrderedSet[str] = OrderedSet()
            for dep in node.unmet_dependencies:
                dep_node_name = self.name_to_buf[dep.name].defining_op_name()
                ancestors.add(dep_node_name)
                ancestors |= name_to_ancestors[dep_node_name]
            name_to_ancestors[node.get_name()] = ancestors
            node.ancestors = ancestors

        for order, node in enumerate(self.nodes):
            node.min_order = order
            node.max_order = order

    def merge_loops(self) -> None:
        for node in self.nodes:
            if not config.loop_ordering_after_fusion:
                continue

            # Even for CPU, if we are using the halide backend, we still need
            # the merge loops steps below
            if not isinstance(node, (SchedulerNode, FusedSchedulerNode)) or (
                not node.is_gpu() and config.cpu_backend != "halide"
            ):
                continue
            for snode in node.get_nodes():
                # merge loops for the scheduler node
                if not isinstance(snode, SchedulerNode) or snode.is_template():
                    continue

                snode.merge_loops()

                # Note that for CPU backend, merging loops will change
                # snode.group. It's fine for Triton backend.
                # But if we simplify update snode.group like this:
                #   group_fn = self.get_backend(snode.node.get_device()).group_fn
                #   snode.group = (snode.node.get_device(), group_fn(snode._sizes))
                # There is still an issue due to different snode in a
                # FusedSchedulerNode having different merged loops.
                # Skip CPU backend for now.

    def fuse_nodes(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        """
        Combine eligible nodes into FusedSchedulerNodes.
        """
        with dynamo_timed(
            "Scheduler.fused_nodes", log_pt2_compile_event=True, log_waitcounter=True
        ):
            for i in range(10):
                
                old_len = len(nodes)
                fusion_log.debug(
                    "===== attempting fusion (%d/10): %d nodes =====",
                    i + 1,
                    old_len,
                )
                nodes = self.fuse_nodes_once(nodes)
                new_len = len(nodes)
                fusion_log.debug(
                    "completed fusion round (%d/10): fused %d nodes into %d nodes\n",
                    i + 1,
                    old_len,
                    new_len,
                )
                if new_len == old_len or new_len == 1:
                    fusion_log.debug(
                        "===== fusion complete (%d iterations) =====", i + 1
                    )
                    break
            return nodes

    def fuse_nodes2(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        """
        Combine eligible nodes into FusedSchedulerNodes.
        """
        with dynamo_timed(
            "Scheduler.fused_nodes", log_pt2_compile_event=True, log_waitcounter=True
        ):
            
            for i in range(10):
                
                old_len = len(nodes)
                fusion_log.debug(
                    "===== attempting fusion (%d/10): %d nodes =====",
                    i + 1,
                    old_len,
                )
                nodes = self.fuse_nodes_once(nodes)
                new_len = len(nodes)
                fusion_log.debug(
                    "completed fusion round (%d/10): fused %d nodes into %d nodes\n",
                    i + 1,
                    old_len,
                    new_len,
                )
                if new_len == old_len or new_len == 1:
                    fusion_log.debug(
                        "===== fusion complete (%d iterations) =====", i + 1
                    )
                    break
            return nodes
           
    
    def process_grouped_nodes(self) -> None:
        """
        Unpack GroupedSchedulerNode into regular nodes.
        """
        new_nodes: list[BaseSchedulerNode] = []
        for node in self.nodes:
            new_nodes.extend(
                node.unpack() if isinstance(node, GroupedSchedulerNode) else [node]
            )
        self.nodes = new_nodes

    def benchmark_fused_nodes(
        self, nodes: Sequence[BaseSchedulerNode]
    ) -> tuple[float, str]:
        """
        Benchmark fused list of nodes and return the execution time
        in milliseconds on randomly generated inputs.
        """
        assert len(nodes) > 0
        device = nodes[0].get_device()
        self.current_device = device
        backend = self.get_backend(device)
        with dynamo_timed(
            "benchmark_fused_nodes",
            log_pt2_compile_event=True,
            dynamo_compile_column_us="compile_time_autotune_time_us",
        ):
            return backend.benchmark_fused_nodes(nodes)

    def generate_kernel_code_from_nodes(
        self, nodes: Sequence[BaseSchedulerNode], benchmark_kernel: bool
    ) -> str:
        """
        Benchmark fused list of nodes and return the execution time
        in milliseconds on randomly generated inputs.
        """
        assert len(nodes) > 0
        device = nodes[0].get_device()
        self.current_device = device
        backend = self.get_backend(device)
        with dynamo_timed("benchmark_fused_nodes"):
            return backend.generate_kernel_code_from_nodes(nodes, benchmark_kernel)

    def benchmark_codegened_module(
        self, module: ModuleType, device: torch.device
    ) -> tuple[float, str]:
        """
        Benchmark fused list of nodes and return the execution time
        in milliseconds on randomly generated inputs.
        """
        self.current_device = device
        backend = self.get_backend(device)
        with dynamo_timed("benchmark_fused_nodes"):
            return backend.benchmark_codegened_module(module)

    def finalize_multi_template_buffers(self) -> None:
        """
        Finalize a backing choice for MultiTemplateBuffers which did not already have a
        choice finalized through fusion. In the case of an extern choice, this will result
        in replacing the SchedulerNode.

        If a MultiTemplateBuffer did not have any fusion opportunities, finalizing a choice
        will force completion of compilation and benchmarking.
        """

        def replace_operation_buffer(
            orig_node: ir.MultiTemplateBuffer, new_node: ir.OperationBuffer
        ) -> None:
            replaced_buf_name = new_node.get_name()
            orig_buf_name = orig_node.get_name()
            assert isinstance(orig_buf_name, str) and isinstance(replaced_buf_name, str)

            replaced_op_name = new_node.get_operation_name()
            orig_op_name = orig_node.get_operation_name()
            assert isinstance(orig_op_name, str) and isinstance(replaced_op_name, str)

            del V.graph.name_to_buffer[replaced_buf_name]
            new_node.name = orig_buf_name

            del V.graph.name_to_op[replaced_op_name]
            new_node.operation_name = orig_op_name

            orig = V.graph.buffers.index(orig_node)
            V.graph.buffers.remove(new_node)
            V.graph.buffers[orig] = new_node
            V.graph.name_to_buffer[orig_buf_name] = new_node

            orig = V.graph.operations.index(orig_node)
            V.graph.operations.remove(new_node)
            V.graph.operations[orig] = new_node
            V.graph.name_to_op[orig_op_name] = new_node

        for i, node in enumerate(self.nodes):
            if isinstance(node, SchedulerNode) and isinstance(
                node.node, ir.MultiTemplateBuffer
            ):
                multi_node = node.node
                if not config.test_configs.force_extern_kernel_in_multi_template:
                    min_node_unfused, _ = multi_node.get_min_choice()
                else:
                    min_node_unfused = next(
                        (
                            timing
                            for timing in multi_node.choice_timings
                            if isinstance(
                                timing,
                                torch._inductor.select_algorithm.ExternKernelCaller,
                            )
                        ),
                    )

                if isinstance(
                    min_node_unfused,
                    torch._inductor.ir.TritonTemplateCallerBase,
                ):
                    node.node.finalize_as_triton_caller(min_node_unfused)
                    continue

                out_tensorbox = min_node_unfused.output_node()
                out_storage = out_tensorbox.data
                assert isinstance(out_storage, ir.StorageBox)
                out_buffer = out_storage.data
                assert isinstance(out_buffer, ir.OperationBuffer)

                out_buffer.layout = multi_node.layout
                replace_operation_buffer(multi_node, out_buffer)
                new_scheduler_node = self.create_scheduler_node(out_buffer)

                self.nodes[i] = new_scheduler_node
                self.name_to_node[node.get_name()] = new_scheduler_node
                self.name_to_fused_node[node.get_name()] = new_scheduler_node

                # We need to reflect the mutation renames that were recorded in the original node
                mutation_renames = {}
                for dep in itertools.chain(
                    node.read_writes.reads, node.unmet_dependencies
                ):
                    if real_name := self.mutation_real_name.get(dep.name, None):
                        mutation_renames[real_name] = dep.name

                def rename_deps(deps: OrderedSet[Dep]) -> OrderedSet[Dep]:
                    return OrderedSet(dep.rename(mutation_renames) for dep in deps)

                new_scheduler_node.unmet_dependencies = rename_deps(
                    new_scheduler_node.unmet_dependencies
                )
                new_scheduler_node.read_writes.reads = rename_deps(
                    new_scheduler_node.read_writes.reads
                )

                for new_out, old_out in zip(
                    new_scheduler_node.get_outputs(), node.get_outputs()
                ):
                    self.name_to_buf[old_out.get_name()] = new_out
                    new_out.users = old_out.users

                new_scheduler_node.min_order = node.min_order
                new_scheduler_node.max_order = node.max_order
                new_scheduler_node.last_usage = node.last_usage

    def _any_atomic_add(self, node_list: Sequence[BaseSchedulerNode]) -> bool:
        return any(
            hasattr(n.node, "data")
            and n.node is not None
            and hasattr(n.node.data, "scatter_mode")
            and n.node.data.scatter_mode == "atomic_add"
            for n in node_list
        )

    def speedup_by_fusion(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> Union[bool, Callable[[], bool]]:
        """
        If config.benchmark_fusion is False, always return True.
        Otherwise, return True if fusion can brings speedup.
        """
        # return True
        
        is_multi_template = any(
            n.is_template()
            and isinstance(n.get_template_node(), ir.MultiTemplateBuffer)
            for n in (node1, node2)
        )
        if not config.benchmark_fusion and not is_multi_template:
            return True

        if (
            node1.is_template()
            and not isinstance(node1.get_template_node(), ir.TritonTemplateBuffer)
            or node1.is_foreach()
            or node2.is_foreach()
        ):
            # TODO support benchmarking epilogue fusion
            return True

        node_list_1 = node1.get_nodes()
        device = node_list_1[0].get_device()
        assert device

        # don't support benchmark fusion for CPU right now.
        if device.type == "cpu":
            return True

        node_list_2 = node2.get_nodes()
        node_list_fused = list(itertools.chain(node_list_1, node_list_2))

        # We can not accurately benchmark kernel using atomic_add
        # due to how we generate random integer inputs.
        # Skip benchmarking them by allowing fusion.
        if self._any_atomic_add(node_list_fused):
            return True

        from triton.compiler.errors import CompilationError

        why = WhyNoFuse(node1, node2)

        device = node_list_fused[0].get_device()
        assert device is not None

        def log_fusion(ms_fused: float, ms1: float, ms2: float) -> None:
            if fusion_log.isEnabledFor(logging.DEBUG):
                if ms_fused < ms1 + ms2:
                    fusion_log.debug(
                        "can fuse (benchmark): fusing %s with %s cause %sx speedup",
                        node1.get_buffer_names(),
                        node2.get_buffer_names(),
                        green_text(f"{(ms1 + ms2) / ms_fused:.3f}"),
                    )
                else:
                    fusion_log.debug(
                        "cannot fuse (benchmark): fusing %s with %s cause %sx slowdown",
                        node1.get_buffer_names(),
                        node2.get_buffer_names(),
                        red_text(f"{ms_fused / (ms1 + ms2):.3f}"),
                    )

        async_compile = torch._inductor.async_compile.AsyncCompile()

        def compile_kernel(
            nodes: Sequence[BaseSchedulerNode],
        ) -> tuple[Optional[LambdaFuture], ModuleType]:
            src_code = self.generate_kernel_code_from_nodes(
                nodes, benchmark_kernel=True
            )
            mod = PyCodeCache.load(src_code)
            if not async_compile.use_process_pool():
                fut = None
            else:
                fut = async_compile.triton(kernel_name="triton_", source_code=src_code)
                assert isinstance(fut, LambdaFuture)

            return (fut, mod)

        # 이 부분에서 multiTemplateBuffer의 여러 choice 중에 하나를 결정해서 정하는 것으로 보임
        # 단, epilogue fusion, prologue fusion에 대해서만 가능하고 mm + mm은 일단은 확인하지 않는 것으로 보임.
        # 만약 mm + mm 이면 epilogue_fusion으로 묶여서 choice 될 것으로 보임.
        # 그리고 multi_template의 경우는 무조건 benchmark를 하기 때문에 code generation이 수행되고 뒤에서 Cache된 결과를 사용하므로 이 부분을 skip하면 에러가 발생하는 것으로 보임.
        if is_multi_template and any(
            n.get_template_node() is not None for n in (node1, node2)
        ):
            epilogue_fusion = node1.get_template_node() is not None
            multi_node = (
                node1.get_template_node()
                if epilogue_fusion
                else node2.get_template_node()
            )
            assert isinstance(multi_node, ir.MultiTemplateBuffer)

            # Eagerly compile and benchmark non-template nodes
            choice_timings = multi_node.choice_timings
            _, ms1 = multi_node.get_min_choice()
            ms2, path2 = (
                self.benchmark_fused_nodes(node_list_2)
                if epilogue_fusion
                else self.benchmark_fused_nodes(node_list_1)
            )

            # Start compiling choices in parallel
            future_choices: list[tuple[Any, Optional[LambdaFuture], ModuleType]] = []
            triton_choices = 0
            for choice, unfused_time in sorted(
                choice_timings.items(), key=operator.itemgetter(1)
            ):
                if not isinstance(choice, torch._inductor.ir.TritonTemplateCallerBase):
                    continue

                # For prologue fusion we check if the underlying template of the choice
                # supports all allowed prologue inputs. If not, we skip this choice in
                # the fusion benchmark.
                # TODO: Remove this check after all Triton templates support prologue fusion.
                # Currently, persistent+TMA Triton template does not due to the TMA-based loads.
                if (
                    not epilogue_fusion
                    and hasattr(choice, "allowed_prologue_inps")
                    and choice.allowed_prologue_inps != multi_node.allowed_prologue_inps
                ):
                    continue

                # if unfused_time >= ms1 + ms2:
                #     break

                triton_choices += 1
                # if triton_choices > config.max_epilogue_benchmarked_choices:
                #     break

                with multi_node.swap_as_triton_caller(choice):
                    future_choices.append((choice, *compile_kernel(node_list_fused)))

            if len(future_choices) == 0:
                return False

            def benchmark_when_ready() -> bool:
                min_ms_fused = float("inf")
                ms_fused_choice = None

                new_timings = {}
                # Benchmark each choice after compilation completes
                for choice, future, mod_fused in future_choices:
                    try:
                        if future is not None:
                            future.result()

                    # Ideally we would more narrowly catch Exceptions here but
                    # triton  will unpredictably error with valid prologue fusions
                    except Exception as e:
                        if fusion_log.isEnabledFor(logging.DEBUG):
                            fusion_log.debug(
                                "Exception in compiling %s: %s",
                                "prologue" if not epilogue_fusion else "epilogue",
                                str(e),
                            )
                        continue
                    with multi_node.swap_as_triton_caller(choice):
                        ms_fused, path = self.benchmark_codegened_module(
                            mod_fused, device
                        )
                        new_timings[choice] = ms_fused
                        if ms_fused < min_ms_fused:
                            min_ms_fused = ms_fused
                            ms_fused_choice = choice

                log_fusion(min_ms_fused, ms1, ms2)
                
                # youngsu define
                # 실제로 빠른지의 여부는 검사하지 말고 그냥 True를 반환하게 하기
                valid_choice_found = ms_fused_choice is not None
                if config.skip_speedup_by_fusion:    
                    if valid_choice_found:
                        multi_node.finalize_as_triton_caller(ms_fused_choice)
                        multi_node._choice_timings = new_timings
                        return True
                    else:
                        return False
                else:
                    if min_ms_fused < (ms1 + ms2) and ms_fused_choice is not None:
                        multi_node.finalize_as_triton_caller(ms_fused_choice)
                        multi_node._choice_timings = new_timings
                        return True
                    else:
                        return False

            return benchmark_when_ready

        else:
            # Start parallel compilation for all three kernels
            future_and_mod_l1 = compile_kernel(node_list_1)
            future_and_mod_l2 = compile_kernel(node_list_2)
            future_and_mod_l1_fused = compile_kernel(node_list_fused)

            def benchmark_when_ready() -> bool:
                from torch._inductor.runtime.triton_heuristics import (
                    NoTritonConfigsError,
                )

                try:
                    # Wait for all compilations to complete
                    for fut in (
                        future_and_mod_l1[0],
                        future_and_mod_l2[0],
                        future_and_mod_l1_fused[0],
                    ):
                        if fut is not None:
                            fut.result()

                    ms1, path1 = self.benchmark_codegened_module(
                        future_and_mod_l1[1], device
                    )
                    if math.isinf(ms1):
                        why("register spilling of the first kernel")
                        return False

                    ms2, path2 = self.benchmark_codegened_module(
                        future_and_mod_l2[1], device
                    )
                    if math.isinf(ms2):
                        why("register spilling of the second kernel")
                        return False

                    ms_fused, path_fused = self.benchmark_codegened_module(
                        future_and_mod_l1_fused[1], device
                    )
                    if math.isinf(ms_fused):
                        why("register spilling of the fused kernel")
                        return False

                    log_fusion(ms_fused, ms1, ms2)

                    # 여기까지 온것은 register spill이 없다는 의미이기 때문에 True로 반환                    
                    if config.turn_on_my_fusion_pass:
                        return True
                    
                    if (
                        is_metric_table_enabled("slow_fusion")
                        and ms_fused >= ms1 + ms2
                        and (path1, path2) not in self.logged_slow_fusion
                    ):
                        self.logged_slow_fusion.add((path1, path2))
                        get_metric_table("slow_fusion").add_row(
                            lambda: {
                                "kernel1_path": path1,
                                "kernel1_latency": ms1,
                                "kernel2_path": path2,
                                "kernel2_latency": ms2,
                                "fused_kernel_path": path_fused,
                                "fused_kernel_latency": ms_fused,
                                "slow_down_ratio": ms_fused / (ms1 + ms2),
                            }
                        )
                    
                    
                    return ms_fused < ms1 + ms2

                except NoTritonConfigsError:
                    return False

                except CompilationError as e:
                    if "Loop-carried variable" in str(e):
                        return True
                    raise

            return benchmark_when_ready

    def get_fused_node(self, node: BaseSchedulerNode) -> BaseSchedulerNode:
        "Look up the node in Scheduler name_to_fused_node"
        return self.name_to_fused_node[node.get_first_name()]
    
    def get_fused_node2(self, node: BaseSchedulerNode) -> BaseSchedulerNode:
        "Look up the node in Scheduler name_to_fused_node2"
        return self.name_to_fused_node2[node.get_first_name()]
    
    def get_fused_node3(self, node: BaseSchedulerNode) -> BaseSchedulerNode:
        "Look up the node in Scheduler name_to_fused_node3"
        return self.name_to_fused_node3[node.get_first_name()]
    
    
    # peak memory 예측해서 SMEM capacity를 넘지 않는 조합만을 남기는게 목표
    def estimate_tile_peak_memory(
        self,
        nodes_in_group,       # 실행 순서대로 정렬된 노드 리스트
        tile_config,
        dtype_bytes
    ):
        """
        Input/Output 타일의 생명 주기를 추적하여 Peak Shared Memory 계산.
        (Op Name과 Buffer Name 불일치 문제 해결 버전)
        """
        
        # 1. [전처리] 이 그룹 내부에서 생성되는 '버퍼 이름'들을 미리 수집
        internal_buffer_names = set()
        for node in nodes_in_group:
            op_name = node.get_name()
            if op_name in tile_config:
                w_buf = tile_config[op_name].get('output_buf_name')
                if w_buf:
                    internal_buffer_names.add(w_buf)

        # 2. 버퍼 수명 관리 딕셔너리
        buffer_lifespan = {} 
        
        # 3. 노드 순회하며 수명 기록
        for step, node in enumerate(nodes_in_group):
            op_name = node.get_name()
            if op_name not in tile_config:
                continue
            
            info = tile_config[op_name]
            
            # --- [A] Input Tiles 처리 (사용 시점 기록) ---
            if 'input_tile' in info:
                for buf_name, tile_shape in info['input_tile'].items():
                    size_bytes = math.prod(tile_shape) * dtype_bytes
                    # (1) 이 버퍼가 내부 생성 버퍼인지 확인
                    is_internal = buf_name in internal_buffer_names
                    
                    if buf_name not in buffer_lifespan:
                        if is_internal: 
                            pass 
                        else:
                            # (2) 외부 입력(Graph Input)인 경우: 처음 발견된 시점이 start
                            buffer_lifespan[buf_name] = {
                                'start': step, 
                                'end': step, 
                                'size': size_bytes,
                                'type': 'external'
                            }
                    else:
                        # 이미 존재하는 버퍼라면 (내부 생산품이든, 이미 본 외부 입력이든)
                        # 현재 step에서 사용되므로 lifespan을 업데이트 해야 함.
                        buffer_lifespan[buf_name]['end'] = max(buffer_lifespan[buf_name]['end'], step)

            # --- [B] Output Tile 처리 (생성 시점 기록) ---
            # 현재 노드가 생성하는 버퍼 이름 가져오기
            write_buf_name = info.get('output_buf_name')
            
            if write_buf_name:
                output_tile_shape = info['output_tile']
                output_size_bytes = math.prod(output_tile_shape) * dtype_bytes
                
                # Output 버퍼 신규 등록 (Start = 현재 step)
                # 만약 inplace 연산 등으로 이미 있다면 덮어쓰거나 갱신 로직 필요 (여기선 신규 할당 가정)
                if write_buf_name not in buffer_lifespan:
                    buffer_lifespan[write_buf_name] = {
                        'start': step, 
                        'end': step, # 일단 현재 step까지. 이후 소비자가 나타나면 늘어남
                        'size': output_size_bytes,
                        'type': 'internal'
                    }
                else:
                    # 드문 경우지만, 같은 버퍼에 여러 번 쓰는 경우 (Accumulation 등)
                    buffer_lifespan[write_buf_name]['end'] = step


        # 4. [후처리] 그룹의 Output(Graph Output) 처리
        # 그룹 내부에서 쓰이고 끝나는게 아니라, 그룹 밖으로 나가는 버퍼는
        # 마지막 step까지(Store 하는 시점) 살아있어야 함.
        
        # 간단한 Heuristic: 내부 버퍼 중 'end'가 'start'랑 같은 경우 output으로 판단.
        # 이 경우 수명을 그룹 끝까지 늘려줌.
        last_step = len(nodes_in_group) - 1
        for buf_name, span in buffer_lifespan.items():
            if span['type'] == 'internal' and span['start'] == span['end']:
                # 생성 직후 내부에서 사용되지 않음 -> 외부로 나가는 Output일 것임
                span['end'] = last_step


        # 5. 타임라인 시뮬레이션 & Peak 계산 (기존과 동일)
        timeline = [0] * (len(nodes_in_group) + 1)
        for buf_info in buffer_lifespan.values():
            start, end, size = buf_info['start'], buf_info['end'], buf_info['size']
            timeline[start] += size
            if end + 1 < len(timeline):
                timeline[end + 1] -= size

        peak_mem = 0
        current_mem = 0
        for change in timeline:
            current_mem += change
            peak_mem = max(peak_mem, current_mem)
            
        return peak_mem
            
            
    def fuse_nodes_once(
        self, nodes: list[BaseSchedulerNode]
    ) -> list[BaseSchedulerNode]:
        """
        Combine eligible nodes into FusedSchedulerNodes.

        This relies on two key functions to control the logic:
            - self.can_fuse(): checks if a fusion is legal
            - self.score_fusion(): assigns priority to a given fusion
        """
        # fusion된 pair들을 저장하기 위함. [[(op0, op1), (op0, op2), ..], [(op4, op5), (op5, op6), ..]]
        # fusion_group = {}
        fused_nodes = OrderedSet(nodes)
        if fusion_log.isEnabledFor(logging.DEBUG):
            fusion_log.debug("fuse_nodes_once, candidates:")
            for node in fused_nodes:
                fusion_log.debug("  %s", node.debug_str_short())

        # These are potential fusions which we are async compiling,
        # and which we will benchmark profitability of.
        pending_fusions: dict[
            BaseSchedulerNode,
            tuple[Callable[[], bool], BaseSchedulerNode, BaseSchedulerNode],
        ] = {}
        

        def fuse_two_nodes(
            node1: BaseSchedulerNode, node2: BaseSchedulerNode
        ) -> BaseSchedulerNode:
            fusion_log.debug("fusing %s with %s", node1.get_name(), node2.get_name())

            device = node1.get_device()
            assert node2.get_device() == device
            node3 = self.get_backend(device).fuse(node1, node2)
            fused_nodes.remove(node1)
            fused_nodes.remove(node2)
            fused_nodes.add(node3)
            self.name_to_fused_node.update(
                {n.get_name(): node3 for n in node3.get_nodes()}
            )
            # print("during fuse_two_nodes", node1, node2)
            return node3

        def fuse_two_nodes2(
            # node_in은 orig_node 내부에 실제로 propagation에 참여하는 node를 각각 하나씩 뽑은 것(fusion을 위한 target)
            # orig_node fusion pair를 할 때 fusion되기 전의 pair 쌍 이름을 위함(아직 fusion되지 않았을 때의 이름) => 사실 사용은 안 할 듯
            # node1, node2는 실제로 해당 과정을 거쳐서 fusion된 경우의 이름을 위함
            node1_in, node2_in, node1: BaseSchedulerNode, node2: BaseSchedulerNode, cache_group
        ) -> BaseSchedulerNode:
            fusion_log.debug("fusing %s with %s", node1.get_name(), node2.get_name())

            device = node1.get_device()
            assert node2.get_device() == device
            node3 = self.get_backend(device).fuse(node1, node2)
            fused_nodes.remove(node1)
            fused_nodes.remove(node2)
            fused_nodes.add(node3)
            self.name_to_fused_node3.update(
                {n.get_name(): node3 for n in node3.get_nodes()}
            )
            
            
            op_to_keys_map = defaultdict(list)
            
            # 실제 self.nodes 객체의 각 node에 tile_info 정보를 갱신하기 위함. 
            for key in cache_group:
                opA, opB = key
                op_to_keys_map[opA].append(key)
                op_to_keys_map[opB].append(key)
            
            
            for op_name in node3.snodes:
                if op_name.get_name() not in op_to_keys_map:
                    continue
                
                source_key = op_to_keys_map[op_name.get_name()][0]
                tile_info = self.fusion_map_cache[source_key][op_name.get_name()]
                
                op_name.tile_info = tile_info
                
            
            # key1 = (node1_in.get_name(), node2_in.get_name())
            # key2 = (node2_in.get_name(), node1_in.get_name())
            # if key1 in self.fusion_map_cache:
            #     node1_in.tile_info = self.fusion_map_cache[key1][node1_in.get_name()]
            #     node2_in.tile_info = self.fusion_map_cache[key1][node2_in.get_name()]
            # else:
            #     node1_in.tile_info = self.fusion_map_cache[key2][node1_in.get_name()]
            #     node2_in.tile_info = self.fusion_map_cache[key2][node2_in.get_name()]
            
            # 각각의 node가 어디와 연결되어있는지 알기 위함.
            # iteration이 끝나도 가지고 있어야지 어떤 node가 어떻게 propagate되는지 알 수 있다.\
            # 예를 들어 op15 : op16, op17, op18 을 통해 op15가 연결된 op들을 찾을 수 있음.
            if node1_in.get_name() not in self.fusion_group:
                self.fusion_group[node1_in.get_name()] = []
            if node2_in.get_name() not in self.fusion_group:
                self.fusion_group[node2_in.get_name()] = []
                
            self.fusion_group[node1_in.get_name()].append(node2_in)
            self.fusion_group[node2_in.get_name()].append(node1_in)
            
            #op들의 tile info를 갱신해놔야지 나중에 propagation에서 갱신된 정보를 통해서 fusion할 수 있음.
            
            return node3
        
        
        
        def resolve_pending_fusions(
            node1: BaseSchedulerNode, node2: BaseSchedulerNode
        ) -> None:
            while (
                self.get_fused_node(node1) in pending_fusions
                or self.get_fused_node(node2) in pending_fusions
            ):
                pending_fusion = pending_fusions.get(
                    self.get_fused_node(node1),
                    pending_fusions.get(self.get_fused_node(node2), None),
                )
                assert pending_fusion is not None
                # print("pending_Fusions", node1, node2, pending_fusions)
                is_speedup, node_key1, node_key2 = pending_fusion
                pending_fusions.pop(node_key1, None)
                pending_fusions.pop(node_key2, None)

                assert self.get_fused_node(node_key1) is node_key1
                assert self.get_fused_node(node_key2) is node_key2

                if not is_speedup() or self.will_fusion_create_cycle(node1, node2):
                    continue

                fuse_two_nodes(node_key1, node_key2)
                

        def resolve_pending_fusions2(
            node1: BaseSchedulerNode, node2: BaseSchedulerNode
        ) -> None:
            while (
                self.get_fused_node3(node1) in pending_fusions
                or self.get_fused_node3(node2) in pending_fusions
            ):
                pending_fusion = pending_fusions.get(
                    self.get_fused_node3(node1),
                    pending_fusions.get(self.get_fused_node3(node2), None),
                )
                assert pending_fusion is not None
                # print("pending_Fusions", node1, node2, pending_fusions)
                is_speedup, node_key1, node_key2 = pending_fusion
                pending_fusions.pop(node_key1, None)
                pending_fusions.pop(node_key2, None)

                assert self.get_fused_node3(node_key1) is node_key1
                assert self.get_fused_node3(node_key2) is node_key2

                if not is_speedup() or self.will_fusion_create_cycle(node1, node2):
                    continue

                fuse_two_nodes(node_key1, node_key2)

############################################################################################################
############################################################################################################    
        def intersection_tile_lists(tile1_list, tile2_list):
            #tile1_list를 기준으로 intersection을 찾아서 저장
            keys1 = set()
            for tiles in tile1_list:
                if not tiles: 
                    continue
                
                keys1.add(tuple(tiles['output_tile'])) 
            
            keys2 = set()
            for tiles in tile2_list:
                if not tiles:
                    continue
                keys2.add(tuple(tiles['output_tile']))
                
            common_tiles = keys1 & keys2
            
            if not common_tiles:
                print("no common_tile shape")
                return {}
        
            group1_list = []
            for t1 in tile1_list:
                key = tuple(t1['output_tile'])
                if key in common_tiles:
                    group1_list.append({
                                'output_buf_name' : t1['output_buf_name'],
                                'input_tile' : t1['input_tile'],
                                'output_tile' : t1['output_tile'],
                                'grid_size' : t1['grid_size'],
                                'reduction' : t1['reduction'],
                                'same_buf_name' : t1['same_buf_name'],
                                'type' : 'vertical_fusion',
                                'reduction_list': t1['reduction_list']
                                })
            
            if not group1_list:
                return {}

            return group1_list

    
        # 실제로 fusion group 내부를 propagation하면서 valid를 check하는 함수
        # BFS 방식을 통해서 모든 fusion group 내부의 nodes로의 propagation 수행
        def propagate_inside_of_fusion_group(node1, node2):
            
            # # propagation해야하는 key가 있는지 확인하는 작업
            # cache_key_group = set()
            # visited = set()
            # # 어떤 node가 fusion group에서 참여했는지를 확인해서 tile_info을 갱신하기 위함
            # entire_key_group = set()
            # key_1 = (node1.get_name(), node2.get_name())
            # key_2 = (node2.get_name(), node1.get_name())
            
            # # 임시로 self.fusion_map_cache를 복사해서 정보를 갱신하기 위함.(나중에 fallback하기 위함)
            # temp_cache = {}
            
            # cache_key1 = None
            # if key_1 in self.fusion_map_cache:
            #     cache_key1 = key_1
                
            # elif key_2 in self.fusion_map_cache:
            #     cache_key1 = key_2
                
            # entire_key_group.add(cache_key1)
            
            # start_nodes = [node1]
            # queue = deque(start_nodes)
            # visited.add(node1)
            # # 현재 node1, node2 pair에 대한 정보 temp_cache에 저장
            # temp_cache[cache_key1]= self.fusion_map_cache[cache_key1]
            
            # changed_map = {}
            # participating_ops = set()
            # intermediate_buffers = set()
            
            # each_node_tile_info = {}
            # # 먼저 해당 nodes를 fusion했을 때 얻을 수 있는 output node를 기준으로 같은 tile shape을 가질 수 있는지를 먼저 확인
            # # 왜냐하면 결국 grid size, block은 모두 하나의 output node를 기준으로 정해질 것이기 때문이다.
            
            # # Forward PASS(start node 기준 기존에 연결 되어있던 모든 node들의 정보를 전파)
            # while queue:
            #     current_op = queue.popleft()
                
            #     # 인접 op를 먼저 순회하기 위함
            #     # 그런데 만약 인접 op가 없으면 continue
            #     participating_ops.add(current_op)
            #     partners = self.fusion_group.get(current_op.get_name(), [])
            #     if not partners:
            #         # print("No partners of current_op.", current_op)
            #         continue
                
            #     for partner_op in partners:
            #         if partner_op not in visited:
            #             visited.add(partner_op)
            #             queue.append(partner_op)

            #         # 이 의미는 current_op가 partner_op의 parent라는 의미(vertical인 경우)
            #         key1 = (current_op.get_name(), partner_op.get_name())
            #         # 이 의미는 current_op가 partner_op의 child라는 의미(vertical인 경우)
            #         key2 = (partner_op.get_name(), current_op.get_name())
            #         #fusion type에 따른 propagation을 수행한다.(vertical, horizontal)
                    
            #         cache_key = None
            #         if key1 in self.fusion_map_cache:
            #             cache_key = key1
            #         elif key2 in self.fusion_map_cache:
            #             cache_key = key2
                    
                    
            #         cache_key_group.add(cache_key)
            #         entire_key_group.add(cache_key)
                    
                    
            #         if cache_key not in temp_cache:
            #             temp_cache[cache_key] = copy.deepcopy(self.fusion_map_cache[cache_key])
                    
            #         info = temp_cache[cache_key]
            #         # vertical, horizontal를 알기 위함
            #         fusion_type = info[current_op.get_name()][0]['type']
                    
            #         if cache_key not in changed_map:
            #             prev = {}
            #             after = {}
                        
            #             # each_node_tile_info에 정보가 없으면 처음 오는 node라는 의미 => 그냥 그전의 temp_cache 정보에서 가져옴
            #             # 굳이 기존 정보가 아예 없는거면 vertical_fusion같은것은 수행할 필요 없음(기존 정보를 그대로 사용)
            #             if current_op.get_name() not in each_node_tile_info and partner_op.get_name() not in each_node_tile_info:
            #                 each_node_tile_info[current_op.get_name()] = temp_cache[cache_key][current_op.get_name()]
            #                 each_node_tile_info[partner_op.get_name()] = temp_cache[cache_key][partner_op.get_name()]
            #                 if fusion_type == 'vertical_fusion':
            #                     intermediate_buffers.add(info[current_op.get_name()][0]['same_buf_name'])
            #                 continue

            #             # current_op의 정보가 이미 있는 경우(이미 each_node_tile_info에 저장된 내용을 prev로 두어야 함)
            #             # current_op에 대해서는 after 정보 사용, partner_op에 대해서는 prev 정보 사용[input output comparing 시에]
            #             elif current_op.get_name() in each_node_tile_info and partner_op.get_name() not in each_node_tile_info:
            #                 prev[current_op.get_name()] = each_node_tile_info[current_op.get_name()]
                            
            #                 # 같은 op에 대해서 intersection을 구하는 것임
            #                 propagate_result = self.comparing_prev_after_tile(prev[current_op.get_name()], temp_cache[cache_key][current_op.get_name()], current_op.get_name())
                            
            #                 after[current_op.get_name()] = propagate_result

            #                 each_node_tile_info[partner_op.get_name()] = temp_cache[cache_key][partner_op.get_name()]
            #                 prev[partner_op.get_name()] = each_node_tile_info[partner_op.get_name()]
                            
            #                 if fusion_type == 'vertical_fusion':
            #                     if cache_key == key1:
            #                         candidate = self.comparing_input_output_tile(partner_op.get_name(), current_op.get_name(), prev[partner_op.get_name()], after[current_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
            #                     else:
            #                         candidate = self.comparing_input_output_tile(current_op.get_name(), partner_op.get_name(), after[current_op.get_name()], prev[partner_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
                                
            #                     intermediate_buffers.add(info[current_op.get_name()][0]['same_buf_name'])    
                                

            #                 else:
            #                     if cache_key == key1:
            #                         candidate = self.comparing_input_input_tile(partner_op.get_name(),current_op.get_name(), prev[partner_op.get_name()], after[current_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
            #                     else:
            #                         candidate = self.comparing_input_input_tile(partner_op.get_name(),current_op.get_name(), prev[partner_op.get_name()], after[current_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
                            
            #                 if not candidate:
            #                     return False, None    
                                                        
            #                 # after는 propagate_result와 prev 정보를 가지고 수행하는거임(vertical or horizontal)
            #                 after[partner_op.get_name()] = candidate[partner_op.get_name()]
            #                 changed_map[cache_key] = {'before' : prev, 'after': after}
                            
            #                 each_node_tile_info[current_op.get_name()] = after[current_op.get_name()]
            #                 each_node_tile_info[partner_op.get_name()] = after[partner_op.get_name()]
                            
            #                 temp_cache[cache_key][current_op.get_name()] = candidate[current_op.get_name()]
            #                 temp_cache[cache_key][partner_op.get_name()] = candidate[partner_op.get_name()]
                            
            #             # current_op가 처음 오는 경우(current_op에 대해서는 prev 정보 그대로 사용, partner_op에 대해서는 after 정보 사용)[input output comparing 시에]
            #             elif current_op.get_name() not in each_node_tile_info and partner_op.get_name() in each_node_tile_info:
            #                 each_node_tile_info[current_op.get_name()] = temp_cache[cache_key][current_op.get_name()]
            #                 prev[current_op.get_name()] = each_node_tile_info[current_op.get_name()]
                            
            #                 prev[partner_op.get_name()] = each_node_tile_info[partner_op.get_name()]
            #                 # 같은 op에 대해서 intersection을 구하는 것임(이전에 저장되어있는 partner_op 정보 , 현재 cache_key에서의 partner_op 정보, op_name)
            #                 propagate_result = self.comparing_prev_after_tile(prev[partner_op.get_name()], temp_cache[cache_key][partner_op.get_name()], current_op.get_name())
                            
            #                 after[partner_op.get_name()] = propagate_result
                            
            #                 if fusion_type == 'vertical_fusion':
            #                     if cache_key == key1:
            #                         candidate = self.comparing_input_output_tile(partner_op.get_name(), current_op.get_name(), after[partner_op.get_name()], prev[current_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
            #                     else:
            #                         candidate = self.comparing_input_output_tile(current_op.get_name(), partner_op.get_name(), prev[current_op.get_name()], after[partner_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
                                
            #                     intermediate_buffers.add(info[current_op.get_name()][0]['same_buf_name'])    
                                

            #                 else:
            #                     if cache_key == key1:
            #                         candidate = self.comparing_input_input_tile(partner_op.get_name(),current_op.get_name(), after[partner_op.get_name()], prev[current_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
            #                     else:
            #                         candidate = self.comparing_input_input_tile(partner_op.get_name(),current_op.get_name(), after[partner_op.get_name()], prev[current_op.get_name()], info[current_op.get_name()][0]['same_buf_name'])
                            
            #                 if not candidate:
            #                     return False, None
                            
            #                 after[current_op.get_name()] = candidate[current_op.get_name()]
            #                 changed_map[cache_key] = {'before' : prev, 'after': after}
            #                 each_node_tile_info[current_op.get_name()] = after[current_op.get_name()]
            #                 each_node_tile_info[partner_op.get_name()] = after[partner_op.get_name()]
            #                 temp_cache[cache_key][current_op.get_name()] = candidate[current_op.get_name()]
            #                 temp_cache[cache_key][partner_op.get_name()] = candidate[partner_op.get_name()]
                            
            #             # 모든게 이미 들어있는 경우(BFS로 인접 노드를 확인하기 때문에 이런 경우는 안 생길 듯)
                        
            # # propagation할 정보가 없으면 output node에 대한 조건만 수행하고 기존 정보 그대로 사용
            # if not cache_key_group:
            #     output_nodes = []
            #     #퓨전 그룹에 참여하는 모든 노드를 순회.
            #     for node in participating_ops:
            #         is_output_node = True
            #         # FusedSchedulerNode인 경우, 모든 하위 노드(snodes)를 검사해야 함.
            #         # 일반 노드인 경우, 자기 자신만 검사하면 됩니다.
            #         nodes_to_check = []
            #         if isinstance(node, FusedSchedulerNode):
            #             nodes_to_check = node.snodes
            #         else:
            #             nodes_to_check = [node]
            #         for sub_node in nodes_to_check:
            #             # 노드의 모든 사용자를 확인
            #             for user_node in sub_node.get_outputs()[0].users:
            #                 # "하나라도 user_node.node가 participating_ops에 있으면"
            #                 if user_node.node in participating_ops:
            #                     # "skip"한다. (즉, 이 노드는 출력 노드가 아님)
            #                     is_output_node = False
            #             if not is_output_node:
            #                 # 이미 출력 노드가 아님을 알았으므로 외부 루프(하위 노드 순회)도 중단합니다.
            #                 break
            #         if is_output_node:
            #             output_nodes.append(node)
                    
            #     copy_tile_map = {}
            #     for op_node in output_nodes:
            #         for i in entire_key_group:
            #             if (op_node.get_name() in i[0] or op_node.get_name() in i[1]) and (op_node.get_name() not in copy_tile_map):
            #                 copy_tile_map[op_node.get_name()] = []
            #                 copy_tile_map[op_node.get_name()] = temp_cache[i][op_node.get_name()]
            #                 continue
                
            #     dim = 0
            #     new_dim = 0
            #     dimension_equal = True
            #     for output_node in output_nodes:
            #         for output_tile in copy_tile_map[output_node.get_name()]:
            #             if dim == 0:
            #                 # 첫번째 output node를 기준으로 dimension check
            #                 dim = len(output_tile['output_tile'])
            #             else:
            #                 new_dim = len(output_tile['output_tile'])
            #                 if new_dim != dim:
            #                     dimension_equal = False
                            
            #     if not dimension_equal :
            #         return False, None
                
            #     # 위의 조건을 모두 성립하면 fusion_map_cache에 정보 저장
            #     for cache_key, updated_info in temp_cache.items():
            #         self.fusion_map_cache[cache_key] = updated_info    
                    
            #     return True, entire_key_group
            
            # # 변경이 있는 부분만 worklist에 저장
            # worklist = deque()
            # # 이미 worklist에 저장되어있는 것인지를 알기 위함.(중복 방지)
            # in_worklist = set()
            # for k,v in changed_map.items():
            #     before = v['before']
            #     after = v['after']
                
            #     opA, opB = k
            #     if before.get(opA) != after.get(opA) or before.get(opB) != after.get(opB):
            #         worklist.append(k)
            #         in_worklist.add(k)
                    
            # # --- Back-propagation: worklist fixed-point algorithm
            # max_iters = 1000
            # iters = 0     
            
            # while worklist and iters < max_iters:
            #     iters += 1
            #     cache_key = worklist.popleft()
            #     in_worklist.remove(cache_key)
                
            #     # print("========================================================", cache_key)
            #     opA_name, opB_name = cache_key

            #     # info = self.fusion_map_cache[cache_key]
            #     info = temp_cache[cache_key]
            
            #     nodeA_dict = { opA_name: info.get(opA_name, []) }
            #     nodeB_dict = { opB_name: info.get(opB_name, []) }
                
                
            #     fusion_type = info[opA_name][0]['type']
                
            #     if fusion_type == 'vertical_fusion':
            #         result = self.comparing_input_output_tile(opB_name, opA_name, info.get(opB_name), info.get(opA_name), info[opA_name][0]['same_buf_name'])
            #     else:
            #         result = self.comparing_input_input_tile(opB_name, opA_name, info.get(opB_name), info.get(opA_name), info[opA_name][0]['same_buf_name'])
                
            #     if not result or not result.get(opA_name) or not result.get(opB_name):
            #         return False, None
                
                
            #     # 이전 tile 정보와 다시 input, output tile shape을 비교했을 때의 tile 정보가 변경이 있는지 확인    
            #     prevA = info.get(opA_name)
            #     prevB = info.get(opB_name)
            #     newA = result.get(opA_name)
            #     newB = result.get(opB_name)
                
                
            #     if prevA != newA or prevB != newB:
            #         # opA,B의 tile map 정보 갱신(temp cache로 간접 갱신 후 마지막에 갱신)
            #         # self.fusion_map_cache[cache_key][opA_name] = result[opA_name]
            #         # self.fusion_map_cache[cache_key][opB_name] = result[opB_name]
            #         temp_cache[cache_key][opA_name] = result[opA_name]
            #         temp_cache[cache_key][opB_name] = result[opB_name]
                    
            #         # 만약 opA에 대한 변경이 있다면
            #         if prevA != newA:
                        
            #             for neighbor_op in self.fusion_group.get(opA_name, []):
            #                 neighbor_name = neighbor_op.get_name()
            #                 # 만약 인접한 node이름이 opB라면 이미 갱신했으니까 pass
            #                 if neighbor_name == opB_name:
            #                     continue
            #                 # 나머지 인접한 node를 fusion_map_cache에서 확인 후 worklist에 저장
            #                 key1 = (opA_name, neighbor_name)
            #                 key2 = (neighbor_name, opA_name)
            #                 if key1 in self.fusion_map_cache:
            #                     if key1 not in in_worklist:
            #                         worklist.append(key1)
            #                         in_worklist.append(key1)
            #                 else:
            #                     if key2 not in in_worklist:
            #                         worklist.append(key2)
            #                         in_worklist.append(key2)
                            
            #         if prevB != newB:
                        
            #             for neighbor_op in self.fusion_group.get(opB_name, []):
            #                 neighbor_name = neighbor_op.get_name()
            #                 # 만약 인접한 node이름이 opA라면 이미 갱신했으니까 pass
            #                 if neighbor_name == opA_name:
            #                     continue
            #                 # 나머지 인접한 node를 fusion_map_cache에서 확인 후 worklist에 저장
            #                 key1 = (opB_name, neighbor_name)
            #                 key2 = (neighbor_name, opB_name)
            #                 if key1 in self.fusion_map_cache:
            #                     if key1 not in in_worklist:
            #                         worklist.append(key1)
            #                         in_worklist.append(key1)
            #                 else:
            #                     if key2 not in in_worklist:
            #                         worklist.append(key2)
            #                         in_worklist.append(key2)
                                    
            #     else:
            #         continue
            
            participating_ops = set()    # 이 퓨전 그룹에 속한 모든 노드 객체
            entire_key_group = set()    # 이 퓨전 그룹에 속한 모든 Pair 키 (예: ('op3', 'op7'))
            # 처음 node1, node2에 대한 key 정보는 저장해놔야 함(어차피 set이여서 중복된 key 못 들어감)
            key1 = (node1.get_name(), node2.get_name())
            key2 = (node2.get_name(), node1.get_name())
            cache_key = None
            if key1 in self.fusion_map_cache:
                cache_key = key1
            elif key2 in self.fusion_map_cache:
                cache_key = key2
            
            if cache_key:
                entire_key_group.add(cache_key)
                
            queue = deque([node1, node2])
            visited = set([node1, node2])

            # 먼저 퓨전 대상이 되는 pair를 모두 찾기(fusion_group에 저장되어있는 fusion이 이미 수행된 노드들의 정보를 가져옴)
            while queue:
                current_op = queue.popleft()
                participating_ops.add(current_op)
                current_name = current_op.get_name()
                
                # self.fusion_group은 노드 이름으로 이웃 노드 객체 리스트를 반환한다고 가정
                for partner_op in self.fusion_group.get(current_name, []):
                    partner_name = partner_op.get_name()
                    
                    key1 = (current_name, partner_name)
                    key2 = (partner_name, current_name)
                    
                    cache_key = None
                    if key1 in self.fusion_map_cache:
                        cache_key = key1
                    elif key2 in self.fusion_map_cache:
                        cache_key = key2
                    
                    if cache_key:
                        # 퓨전 대상이 되는 Pair(Edge)만 entire_key_group에 추가
                        entire_key_group.add(cache_key)
                        
                        if partner_op not in visited:
                            visited.add(partner_op)
                            queue.append(partner_op)

            
            # === 2. "Node-Centric" 상태 맵 초기화 ===
            # { 'op_name': [현재 유효한 tile_info 리스트], ... }
            # node_tile_infos를 통해서 원본은 건드리지 않고 만약 fusion이 불가능할 때 fallback할 수 있게 함
            node_tile_infos = {}

            # 1. 모든 참여 노드의 맵을 None으로 초기화
            # for node in participating_ops:
            #     node_tile_infos[node.get_name()] = None

            # 2. Pair를 순회하며 각 노드의 타일 정보를 deepcopy로 가져옴
            #    (각 노드의 "초기" 후보 리스트를 설정)
            for key in entire_key_group:
                opA_name, opB_name = key
                # 원본 캐시를 수정하지 않기 위해 깊은 복사 사용
                pair_info = copy.deepcopy(self.fusion_map_cache[key]) 
                
                node_tile_infos[key] = {}
                node_tile_infos[key][opA_name] = pair_info[opA_name]
                node_tile_infos[key][opB_name] = pair_info[opB_name]


            # === 3. Fixed-Point Propagation (핵심 수정) ===
            worklist = deque(participating_ops)
            # in_worklist는 나중에 어차피 비교할 ops간의 중복되게 비교하는 것을 피하기 위함. in_worklist에 이미 있으면 이후에 
            in_worklist = set(participating_ops)
            
            iters = 0
            max_iters = len(participating_ops) ** 2 # 무한 루프 방지
            # each_node_tile_infos = {}

            while worklist and iters < max_iters:
                iters += 1
                
                current_node = worklist.popleft()
                in_worklist.remove(current_node)
                current_name = current_node.get_name()
                
                
                # 현재 노드('current_node')의 possible candidates을 모든 이웃('partner_op')과 비교
                for partner_op in self.fusion_group.get(current_name, []):
                    partner_name = partner_op.get_name()

                    if partner_op not in participating_ops:
                        continue

                    key1 = (current_name, partner_name)
                    key2 = (partner_name, current_name)
                    cache_key = key1 if key1 in entire_key_group else (key2 if key2 in entire_key_group else None)
                    
                    if not cache_key:
                        continue # 이 Pair는 퓨전 대상이 아님

                    
                    # 퓨전 Pair의 상세 정보(버퍼 이름, 타입) 로드
                    try:
                        original_pair_info = self.fusion_map_cache[cache_key]
                        ref_info_A = original_pair_info[current_name][0]
                        fusion_type = ref_info_A['type']
                        same_buf_name = ref_info_A['same_buf_name']
                    except (KeyError, IndexError):
                        continue 
                    
                    # 여기에 들어가기 전에 each_node_tile_infos의 정보로 현재의 cache_key의 정보 갱신(현재를 기준으로 intersection 찾기??)
                    # each_node_tile_infos에는 계속 갱신되는 tile 정보가 저장되어있음. 해당 정보를 
                    current_tile_list = node_tile_infos[cache_key][current_name]
                    partner_tile_list = node_tile_infos[cache_key][partner_name]
                    
                    result_dict = {}
                    if fusion_type == 'vertical_fusion':
                        # 'comparing_input_output_tile'은 (consumer, producer, ...) 순서라고 가정
                        if cache_key == key1: # current=producer, partner=consumer
                            result_dict = self.comparing_input_output_tile(partner_name, current_name, partner_tile_list, current_tile_list, same_buf_name)
                        else: # partner=producer, current=consumer
                            result_dict = self.comparing_input_output_tile(current_name, partner_name, current_tile_list, partner_tile_list, same_buf_name)
                    else: # horizontal_fusion
                        # 'comparing_input_input_tile'은 순서가 무관하다고 가정
                        result_dict = self.comparing_input_input_tile(current_name, partner_name, current_tile_list, partner_tile_list, same_buf_name)
                    
                    # --- 2. 논리적 모순 검사 ---
                    if not result_dict or not result_dict.get(current_name) or not result_dict.get(partner_name):
                        return False, None # 만약 만족하는 타일 형태 후보군이 없다면 False

                    new_current_list = result_dict[current_name]
                    new_partner_list = result_dict[partner_name]

                    
                    # 여기에서 new로 나온 tile shape을 entire_key_cache에 있는 모든 tile shape에 전파하는 방식으로 수행하자(수정된 곳이 있을 때 전파하는 방식)
                    # --- 3. 제약 조건 전파 (가장 중요한 버그 수정) ---
                    
                    for key_to_update in entire_key_group:
                        if current_name == key_to_update[0] or current_name == key_to_update[1]:
                            list_in_other_pair = node_tile_infos[key_to_update][current_name]
                            intersection_list = intersection_tile_lists(list_in_other_pair, new_current_list)
                            if len(intersection_list) < len(list_in_other_pair):
                                node_tile_infos[key_to_update][current_name] = intersection_list
                                for neighbor in self.fusion_group.get(current_name, []):
                                    if neighbor != partner_op and neighbor in participating_ops and neighbor not in in_worklist:
                                        worklist.append(neighbor)
                                        in_worklist.add(neighbor)
                    
                    
                    # # 'current_node'의 타일 리스트가 줄어들었는지(제약이 생겼는지) 확인
                    # if len(new_current_list) < len(current_tile_list):
                    #     # Node-Centric 맵에 *최신* 리스트로 갱신     
                    #     # 바뀌는 정보가 있을 때마다 전체에 전달해준다.(오래된 데이터가 남지 않도록)
                    #     # for key_to_update in entire_key_group:
                    #     #     if current_name == key_to_update[0] or current_name == key_to_update[1]:
                    #     #         list_in_other_pair = node_tile_infos[key_to_update][current_name]
                    #     #         intersection_list = self.intersection_tile_lists(list_in_other_pair, new_current_list)
                    #     #         if len(intersection_list) < len(list_in_other_pair):
                    #     #             node_tile_infos[key_to_update][current_name] = intersection_list
                                    
                    #     # 'current_node'에 새로운 제약이 생겼으므로, 
                    #     # 이 제약 조건을 *다른 모든* 이웃에게도 전파해야 함
                    #     for neighbor in self.fusion_group.get(current_name, []):
                    #         if neighbor != partner_op and neighbor in participating_ops and neighbor not in in_worklist:
                    #             worklist.append(neighbor)
                    #             in_worklist.add(neighbor)
                    
                    
                    for key_to_update in entire_key_group:
                        if partner_name == key_to_update[0] or partner_name == key_to_update[1]:
                            list_in_other_pair = node_tile_infos[key_to_update][partner_name]
                            intersection_list = intersection_tile_lists(list_in_other_pair, new_partner_list)
                            if len(intersection_list) < len(list_in_other_pair):
                                node_tile_infos[key_to_update][partner_name] = intersection_list
                                for neighbor in self.fusion_group.get(partner_name, []):
                                    if neighbor != current_node and neighbor in participating_ops and neighbor not in in_worklist:
                                        worklist.append(neighbor)
                                        in_worklist.add(neighbor)
                    
                    # # 'partner_op'의 타일 리스트가 줄어들었는지 확인
                    # if len(new_partner_list) < len(partner_tile_list):
                    #     # Node-Centric 맵에 *최신* 리스트로 갱신
                    #     # for key_to_update in entire_key_group:
                    #     #     if partner_name == key_to_update[0] or partner_name == key_to_update[1]:
                    #     #         list_in_other_pair = node_tile_infos[key_to_update][partner_name]
                    #     #         intersection_list = self.intersection_tile_lists(list_in_other_pair, new_partner_list)
                    #     #         if len(intersection_list) < len(list_in_other_pair):
                    #     #             node_tile_infos[key_to_update][partner_name] = intersection_list
                        
                    #     # 'partner_op'에 새로운 제약이 생겼으므로, 
                    #     # 이 제약 조건을 *다른 모든* 이웃에게도 전파해야 함
                    #     for neighbor in self.fusion_group.get(partner_name, []):
                    #         if neighbor != current_node and neighbor in participating_ops and neighbor not in in_worklist:
                    #             worklist.append(neighbor)
                    #             in_worklist.add(neighbor)

            if iters >= max_iters:
                return False, None, None # 무한 루프 발생
            
            # 위에서 inner_propagation을 해서 fusion_map_cache에 모두 저장되어있음.
            
            # propagation이 모두 완료된 후에 내부의 buffer를 다 돌면서 공통된 buffer에 대해서 동일한 stride로 접근하는지를 확인
            # V.graph.sizevars.stride_hints(dep.index, dep.var_names) 이용
            
            # output nodes를 확인해서 만약 output nodes의 같은 tile shape을 가지 집합이 있으면 valid하게 fusion 가능한 것으로 판단
            output_nodes = []

            #퓨전 그룹에 참여하는 모든 노드를 순회.
            for node in participating_ops:
                is_output_node = True
                # FusedSchedulerNode인 경우, 모든 하위 노드(snodes)를 검사해야 함.
                # 일반 노드인 경우, 자기 자신만 검사하면 됩니다.
                nodes_to_check = []
                if isinstance(node, FusedSchedulerNode):
                    nodes_to_check = node.snodes
                else:
                    nodes_to_check = [node]

                for sub_node in nodes_to_check:
                    # 노드의 모든 사용자를 확인
                    for user_node in sub_node.get_outputs()[0].users:
                        # "하나라도 user_node.node가 participating_ops에 있으면"
                        if user_node.node in participating_ops:
                            # "skip"한다. (즉, 이 노드는 출력 노드가 아님)
                            is_output_node = False
                    
                    if not is_output_node:
                        # 이미 출력 노드가 아님을 알았으므로 외부 루프(하위 노드 순회)도 중단합니다.
                        break

                if is_output_node:
                    output_nodes.append(node)
                            
            # output tile dimension check(dimension이 같아야지 같은 loop structure로 만들어 낼 수 있다.)
            dim = 0
            dimension_equal = True
            for output_node in output_nodes:
                output_node_name = output_node.get_name()
                
                for key in entire_key_group:
                    if output_node_name == key[0]:
                        tile_list = node_tile_infos[key][output_node_name]
                        break
                    elif output_node_name == key[1]:
                        tile_list = node_tile_infos[key][output_node_name]
                        break
                
                if not tile_list:
                    return False, None, None # 이 출력 노드가 만족하는 타일이 하나도 없음

                for tile_info in tile_list:
                    current_dim = len(tile_info['output_tile'])
                    
                    if dim == 0:
                        dim = current_dim # 첫 번째 노드를 기준으로 차원 설정
                    elif current_dim != dim:
                        dimension_equal = False
                        break
                if not dimension_equal:
                    break
                    
            if not dimension_equal:
                return False, None, None
            
            
            # 첫번째 output node를 기준으로 DFS를 통해서 모든 NODE로의 tile shape 정보를 1:1로 매핑
            standard_output_node = output_nodes[0]
            standard_output_node_name = standard_output_node.get_name()
            
            start_cache_key = None
            for key in entire_key_group:
                if standard_output_node_name == key[0] or standard_output_node_name == key[1]:
                    start_cache_key = key
                    break
            
            output_candidates = node_tile_infos[start_cache_key][standard_output_node_name]
            
            valid_config = []
            
            # 특정 buf_name의 비교만을 위한 함수
            def get_shape_from_tile_info(tile_info, target_buf_name):
                # 1. Input Tile에서 확인
                if target_buf_name in tile_info.get('input_tile', {}):
                    return tuple(tile_info['input_tile'][target_buf_name])
                
                # 2. Output Tile에서 확인 (자신의 출력 버퍼인 경우)
                # (tile_info 생성 시 'output_buf_name'을 저장해뒀다고 가정)
                if tile_info.get('output_buf_name') == target_buf_name:
                    return tuple(tile_info['output_tile'])
            
            
            # DFS로 그룹 내의 각 노드에 대한 tile shape을 모두 1:1로 매핑하기 위함
            def backtrack(current_config):
                # current_config: { 'op_name': selected_tile_info_dict, ... }
        
                # [종료 조건] 모든 참여 노드가 이미 current_config에 모두 포함되있으면 종료
                if len(current_config) == len(participating_ops):
                    valid_config.append(current_config.copy())
                    return

                # [탐색 확장] 
                # 현재 방문한 노드들의 '이웃' 중에서, 아직 방문하지 않은 '다음 노드'
                next_node = None
                fixed_node_name = None
                
                visited_names = sorted(list(current_config.keys()))
                
                for visited_name in visited_names:
                    # visited_name의 이웃 노드들 조회
                    existing_neighbors = self.fusion_group.get(visited_name, [])
                    
                    # fusion_group에 아직 반영되지 않아서
                    current_neighbors = list(existing_neighbors) 
                    
                    if visited_name == node1.get_name():
                        if node2 not in current_neighbors:
                            current_neighbors.append(node2)
                    elif visited_name == node2.get_name():
                        if node1 not in current_neighbors:
                            current_neighbors.append(node1)
                            
                    # 3. 통합된 이웃 리스트 순회
                    for neighbor in current_neighbors:
                        if neighbor in participating_ops and neighbor.get_name() not in current_config:
                            next_node = neighbor
                            fixed_node_name = visited_name
                            break
                    if next_node: 
                        break
                
                # 갈곳이 없으면 끝
                if not next_node:
                    return
                
                next_node_name = next_node.get_name()
                key1 = (fixed_node_name, next_node_name)
                key2 = (next_node_name, fixed_node_name)
                
                cache_key = key1 if key1 in entire_key_group else (key2 if key2 in entire_key_group else None)
                
                # current node의 타일 정보
                fixed_tile_info = current_config[fixed_node_name]
                
                # 어떤 버퍼를 기준으로 확인해야하기 때문에 fusion_map_cache의 정보 이용(공통된 버퍼 이름만을 가져오기 위함)
                pair_rule = self.fusion_map_cache[cache_key]
                ref_info = pair_rule[cache_key[0]][0] 
                same_buf_name = ref_info['same_buf_name']
                # smae_buf_name = fixed_tile_info['same_buf_name']
                
                # [매핑 검사] fixed node가 가진 same_buf_name의 tile shape 구하기
                required_shape = get_shape_from_tile_info(fixed_tile_info, same_buf_name)
                candidates = node_tile_infos[cache_key][next_node_name]
                for candidate in candidates :
                    # neighbor node가 가진 tile shape 구하기
                    candidate_shape = get_shape_from_tile_info(candidate, same_buf_name)

                    # 같은 shape 있으면 mapping
                    if candidate_shape == required_shape:
                        current_config[next_node_name] = candidate
                        # DFS로 쭉 따라가는 방식
                        backtrack(current_config)
                        del current_config[next_node_name]
                
            
            # 각 tile에 대한 1:1 매핑을 하기 위함(시작점)
            for each_tile in output_candidates:
                initial_config = {standard_output_node_name : each_tile}
                backtrack(initial_config)
            
            final_valid_config = []
            # output node들의 grid size가 같은지(dimension별로) 모두 확인해서 실제로 valid 여부를 결정
            for config in valid_config:
                reference_grid_size = None
                is_consistent = True
                for out_node in output_nodes:
                    node_name = out_node.get_name()
                    tile_info = config[node_name]
                    # 하나의 커널에서 타일 개수(블록 개수)가 같은지 확인하는 과정[grid shape이 완전히 같은지를 확인하는 방식]
                    current_grid_size = tuple(tile_info['grid_size'])
                    
                    if reference_grid_size is None:
                        reference_grid_size = current_grid_size
                    # 만약 grid size가 다르면 fusion 불가능한 것으로 판단
                    elif reference_grid_size != current_grid_size:
                        is_consistent = False
                        return False, None, None
            
                if is_consistent:
                    final_valid_config.append(config)
            
            if not final_valid_config:
                return False, None, None
            
            
            # final_valid_config 중에서도 shared memory capacity를 넘지 않고 memory traffic cost가 적은 것으로 top-k(일단 20개)가 만큼 뽑아서 사용
            # A100 기준
            MAX_SHARED_MEM_BYTES = 65536
            DTYPE_BYTES = 4 # float32 기준
            scored_configs = []
            # top-k개의 tile-config만을 모은 마지막 tile config 모음
            last_config = []
            # participating ops를 실행 순서대로 정렬해야 함.
            topo_ops = self.topological_sort_schedule(participating_ops)
            

            for config in final_valid_config:
                estimated_peak_memory = self.estimate_tile_peak_memory(topo_ops, config, 4)
                if estimated_peak_memory > MAX_SHARED_MEM_BYTES:
                    continue
                
                
                # traffic = grid size * (External Input tiles + External Output tiles)
                ref_node_name = output_nodes[0].get_name()
                grid_dims = config[ref_node_name]['grid_size']
                num_blocks = math.prod(grid_dims)
                
                # 즉, DRAM ACCESS가 발생하는 tile만 계산해보는거임.
                tile_traffic_vol = 0
                
                internal_buffer_names = set()
                for node in participating_ops:
                    op_name = node.get_name()
                    if op_name in config:
                        # config에 write_buffer_name 정보가 있다고 가정
                        # (없다면 node 객체에서 output name을 추출하는 로직으로 대체 필요)
                        w_buf = config[op_name].get('write_buffer_name')
                        if w_buf:
                            internal_buffer_names.add(w_buf)
                                
                for node in participating_ops:
                    op_name = node.get_name()
                    if op_name not in config: continue
                    
                    info = config[op_name]
                
                    # (A) Inputs Traffic: 그룹 외부에서 오는 입력만 계산
                    if 'input_tile' in info:
                        for buf_name, tile_shape in info['input_tile'].items():
                            # 버퍼 이름으로 내부/외부 판별
                            if buf_name not in internal_buffer_names:
                                tile_traffic_vol += math.prod(tile_shape)
                    
                    # (B) Outputs Traffic: 그룹의 최종 출력만 계산 (Global Store 발생)
                    if node in output_nodes:
                        tile_traffic_vol += math.prod(info['output_tile'])
                
                traffic_cost = num_blocks * tile_traffic_vol
                
                scored_configs.append((traffic_cost, config))
                
            # traffic_cost를 기준으로 sorting
            # 후보 개수가 너무 많은 경우 20개만 뽑아서 비교한다.
            scored_configs.sort(key=lambda x: x[0])
            if len(scored_configs) > 20:
                last_config = [x[1] for x in scored_configs[:20]]
            
            else :
                last_config = [x[1] for x in scored_configs[:]]
            
            if not last_config:
                return False, None, None
                        
            
            valid_cache_update = defaultdict(lambda: defaultdict(list))
            
            # 구조: { (opA, opB): {'opA': set(), 'opB': set()} }
            seen_tiles = defaultdict(set)

            # 2. 최종 검증된 설정(config)들을 순회하며 Pair별 정보 추출
            for config in last_config:
                for cache_key in entire_key_group:
                    opA_name, opB_name = cache_key
                    
                    # 현재 config에서 해당 노드들의 타일 정보 가져오기
                    determined_info_A = config[opA_name]
                    determined_info_B = config[opB_name]
                    # 타일 식별자 생성 (중복 체크용, output_tile만 비교하거나 전체 딕셔너리 내용 비교)
                    target_output_tile_A = tuple(determined_info_A['output_tile'])
                    original_candidates_A = self.fusion_map_cache[cache_key][opA_name]
                    original_candidates_B = self.fusion_map_cache[cache_key][opB_name]
                    
                    correct_tile_info_A = None
                    correct_tile_info_B = None
                    
                    # 실제 cache_key에 있는 tile 정보를 봐야지 same_buf_name의 오류가 안생김.
                    for cand in original_candidates_A:
                        if tuple(cand['output_tile']) == target_output_tile_A:
                            correct_tile_info_A = cand
                            # 찾았으면, 이 후보가 가진 same_buf_name이 이 Pair에 맞는 진짜 이름입니다.
                            break
                        
                    if correct_tile_info_A:
                        target_buf_name = correct_tile_info_A['same_buf_name']
                        target_output_tile_B = tuple(determined_info_B['output_tile'])
                        
                        for cand in original_candidates_B:
                            if (tuple(cand['output_tile']) == target_output_tile_B and cand['same_buf_name'] == target_buf_name):
                                correct_tile_info_B = cand
                                break
                            
                    key_A = tuple(correct_tile_info_A['output_tile'])
                    key_B = tuple(correct_tile_info_B['output_tile'])
                    buf_name = correct_tile_info_A['same_buf_name']
                    
                    pair_signature = (key_A, key_B, buf_name)
                    
                    # # opA에 대한 정보 저장
                    # if key_A not in seen_tiles[cache_key][opA_name]:
                    #     valid_cache_update[cache_key][opA_name].append(tile_info_A)
                    #     seen_tiles[cache_key][opA_name].add(key_A)
                        
                    # # opB에 대한 정보 저장
                    # if key_B not in seen_tiles[cache_key][opB_name]:
                    #     valid_cache_update[cache_key][opB_name].append(tile_info_B)
                    #     seen_tiles[cache_key][opB_name].add(key_B)
                        
                    # 바로 tile_info_A,B 를 저장하게되면 same_buf_name이 달라질 수 있음.
                    # final_valid_config에는 어떤 buf와의 융합인지가 뒤죽박죽으로 되어있어서 달라질 수 있음.
                    if pair_signature not in seen_tiles[cache_key]:
                        valid_cache_update[cache_key][opA_name].append(correct_tile_info_A)
                        valid_cache_update[cache_key][opB_name].append(correct_tile_info_B)
                        
                        seen_tiles[cache_key].add(pair_signature)
            
            # 3. 원본 캐시(self.fusion_map_cache)에 final_valid_tile에 대한 것만 덮어쓰기
            for cache_key, nodes_dict in valid_cache_update.items():
                opA_name, opB_name = cache_key
                self.fusion_map_cache[cache_key][opA_name] = nodes_dict[opA_name]
                self.fusion_map_cache[cache_key][opB_name] = nodes_dict[opB_name]
            
            
            
            
            # 최종 결과를 원래의 Pair-Centric 캐시에 덮어씀(단 완전 1:1 매핑으로 저장된게 아니라 가능한 tile shape에 대한 정보를 모두 저장한 것에 불과)
            # 실제로 사용해야하는 config는 위의 final_valid_config 정보임
            # for cache_key in entire_key_group:
            #     opA_name, opB_name = cache_key
                
            #     if opA_name in node_tile_infos:
            #         self.fusion_map_cache[cache_key][opA_name] = node_tile_infos[cache_key][opA_name]
            #     if opB_name in node_tile_infos:
            #         self.fusion_map_cache[cache_key][opB_name] = node_tile_infos[cache_key][opB_name]
            
            entire_key_group = list(entire_key_group)
            
            return True, entire_key_group, final_valid_config
        
        # propagation valid 여부를 확인해서 가능한 fusion인지 판별
        def check_valid_propagation(node1, node2):
            
            # 만약 node1 혹은 node2가 이전에 저장된 fusion group에 한번이라도 속한다면 기존 node의 tile info를
            # 사용해야 함.
            # 예를 들어 op1, op2 fusion pair하고 op1, op3 fusion pair하면 op1의 기존 정보를 사용
            
            # current_possible_fusion_pair_info = self.fusion_map_cache[(node1.get_name(), node2.get_name())]
            
            valid, cache_group, valid_config = propagate_inside_of_fusion_group(node1, node2)
            
            if valid:
                return True, cache_group, valid_config
            
            return False , None, None
            # return True
        
        # 이 부분을 고쳐서 tile pair를 가지는 것끼리 fusion이 가능하도록 만들어보려고 한다.
        # 실제 propagation이 가능한지 확인해서 가능한 경우 fusion하도록 한다.
        
        # 실제로 fusion하려고 했는데 can fuse에서 이전에 수행되어야 하는 node가 있어서 skip된 경우에 holding_fusion_pair에 넣어놓고 마지막에 빈 경우가 나올 때 까지 fusion한다.
        holding_fusion_pair = []
        if config.turn_on_my_fusion_pass:
            possible_fusions = self.get_possible_fusions2(nodes)
            
            # for node1, node2 in self.all_fusions:
            # 제약 조건을 추가한 경우의 fusion pair 찾기
            for node1, node2, buf_name in possible_fusions:
                
                
                resolve_pending_fusions2(node1, node2)
                
                # 각 op가 valid한 tile shape을 가지는지 확인해서 True인 경우에만 fusion
                # 이 때  node1, node2가 FusedScheulderNode인 경우를 생각해야 함.
                node1_in = None
                node2_in = None
                mm_checker1 = False
                mm_checker2 = False

                # fused_node를 돌면서 mm연산이 있는 두 op간의 fusion을 할 때에는 check = False로 반환
                fused_node1 = self.get_fused_node3(node1)
                fused_node2 = self.get_fused_node3(node2)
                
                # cycle이 2번 이상 도는 경우 생기는 문제를 해결
                if isinstance(node1, FusedSchedulerNode) and isinstance(node2, FusedSchedulerNode):
                    # FusedSchedulerNode보면서 write_buffer로 쓰는 node가 있는지 확인하고 있으면 vertical 가능
                    found1 = False
                    found2 = False
                    for op_node in node1.snodes:
                        if op_node.tile_info[0]['output_buf_name'] == buf_name:
                            node1_in = op_node
                            found1 = True
                        
                        if isinstance(op_node.node, ir.MultiTemplateBuffer):
                            mm_checker1 = True
                    
                    if not found1:
                        for op1_node in node1.snodes:
                            # mm연산의 경우 input tile이 None이여서 key가 존재하지 않는다. 또한 horizontal fusion이 불가능하다.
                            for read_buf_name in op1_node.tile_info[0]['input_tile'].keys():
                                if read_buf_name == buf_name:
                                    node1_in = op1_node
                                    found2 = True
                                    break
                            if found2 :
                                break
                    found2 = False
                    
                    for op2_node in node2.snodes:
                        for read_buf_name in op2_node.tile_info[0]['input_tile'].keys():
                            if read_buf_name == buf_name:
                                node2_in = op2_node
                                found2 = True
                                break
                        if isinstance(op2_node.node, ir.MultiTemplateBuffer):
                            mm_checker2 = True
                        if found2 :
                            break
                               
                elif isinstance(node1, FusedSchedulerNode) and not isinstance(node2, FusedSchedulerNode):
                    found1 = False
                    found2 = False
                    for op_node in node1.snodes:
                        if op_node.tile_info[0]['output_buf_name'] == buf_name:
                            node1_in = op_node
                            found1 = True
                        
                        if isinstance(op_node.node, ir.MultiTemplateBuffer):
                            mm_checker1 = True
                    
                    if not found1:
                        for op1_node in node1.snodes:
                            
                            for read_buf_name in op1_node.tile_info[0]['input_tile'].keys():
                                if read_buf_name == buf_name:
                                    node1_in = op1_node
                                    found2 = True
                                    break
                            if found2 :
                                break
                    
                    if isinstance(node2.node, ir.MultiTemplateBuffer):
                        mm_checker2 = True
                    node2_in = node2
                
                elif not isinstance(node1, FusedSchedulerNode) and isinstance(node2, FusedSchedulerNode):
                    found1 = False
                    found2 = False
                    node1_in = node1
                    
                    if isinstance(node1.node, ir.MultiTemplateBuffer):
                        mm_checker1 = True
                    
                    for op2_node in node2.snodes:
                        for read_buf_name in op2_node.tile_info[0]['input_tile'].keys():
                            if read_buf_name == buf_name:
                                node2_in = op2_node
                                found2 = True
                                break
                        if isinstance(op2_node.node, ir.MultiTemplateBuffer):
                            mm_checker2 = True
                        if found2 :
                            break

                else:
                    if isinstance(node1.node, ir.MultiTemplateBuffer):
                            mm_checker1 = True
                    if isinstance(node2.node, ir.MultiTemplateBuffer):
                            mm_checker2 = True
                    node1_in = node1
                    node2_in = node2
            

                # 첫번째 cycle에서는 node1, node2가 모두 개별 op
                if isinstance(fused_node1, FusedSchedulerNode) and isinstance(fused_node2, FusedSchedulerNode):
                    for op_node in fused_node1.snodes:
                        if isinstance(op_node.node, ir.MultiTemplateBuffer):
                            mm_checker1 = True
                            
                    for op2_node in fused_node2.snodes:
                        if isinstance(op2_node.node, ir.MultiTemplateBuffer):
                            mm_checker2 = True
                            
                elif isinstance(fused_node1, FusedSchedulerNode) and not isinstance(fused_node2, FusedSchedulerNode):
                    for op_node in fused_node1.snodes:
                        if isinstance(op_node.node, ir.MultiTemplateBuffer):
                            mm_checker1 = True
                            
                    if isinstance(fused_node2.node, ir.MultiTemplateBuffer):
                        mm_checker2 = True        
                            
                elif not isinstance(fused_node1, FusedSchedulerNode) and isinstance(fused_node2, FusedSchedulerNode):
                    if isinstance(fused_node1.node, ir.MultiTemplateBuffer):
                        mm_checker1 = True
                    for op2_node in fused_node2.snodes:
                        if isinstance(op2_node.node, ir.MultiTemplateBuffer):
                            mm_checker2 = True
                else:
                    if isinstance(fused_node1.node, ir.MultiTemplateBuffer):
                        mm_checker1 = True
                    if isinstance(fused_node2.node, ir.MultiTemplateBuffer):
                        mm_checker2 = True            
                            
                
                # 이미 fusion group에 node1, node2가 같이 들어가 있는 경우에는 skip
                # PyTorch에서 사용하는 long distance까지 사용해보자
                # 먼저 cycle, distant를 확인하고 그 다음에 valid한지를 확인해서 fuse 수행
                
                if (not self.will_fusion_create_cycle(fused_node1, fused_node2)) and (fused_node1 != fused_node2) and (not self.are_long_distant_nodes(fused_node1, fused_node2)):
                    # mm연산 후에 reduction이 오면 불가능하게 check
                    # if mm_checker1 and fused_node2.is_reduction():
                    #     check = False
                    # else:
                    check, cache_group, valid_config = check_valid_propagation(node1_in, node2_in)
                    
                    if check:
                        # check에서 fusion이 valid한지의 여부를 1차적으로 판별(tile 일관성 check)
                        # 이차적으로 실제 후보들에 대해 register spill과 같은 실제 성능 문제가 있는지 판별
                        
                        
                        # 비동기적으로 수행하지 말고 바로 결정하도록
                        # speedup_result = self.speedup_by_fusion(fused_node1, fused_node2)
                        
                        # is_safe_to_fuse = False
                        # if callable(speedup_result):
                        #     fusion_log.debug(f"Waiting for sync benchmark: {fused_node1}, {fused_node2}")
                        #     try:
                        #         is_safe_to_fuse = speedup_result() # <- 동기식 호출 (BLOCKING)
                        #     except Exception as e:
                        #         fusion_log.warning(f"Benchmark failed for {fused_node1}, {fused_node2}: {e}")
                        #         is_safe_to_fuse = False # 컴파일 오류 시 퓨전 거부
                        # elif speedup_result:
                        #     is_safe_to_fuse = True
                            
                        # if is_safe_to_fuse:
                            fuse_two_nodes2(node1_in, node2_in, fused_node1, fused_node2, cache_group)
            
            nodes = sorted(fused_nodes, key=lambda x: x.min_order)
            nodes = self.topological_sort_schedule(nodes)
            self.prune_redundant_deps(nodes)
            return nodes        
        
        else:
            for node1, node2 in self.get_possible_fusions(nodes):
                # if either node is in a pending fusion, resolve it.
                # since we iterate on potential fusions based on profitability
                # the first potential fusion should take precedence.
                resolve_pending_fusions(node1, node2)
                node1 = self.get_fused_node(node1)
                node2 = self.get_fused_node(node2)
                
                if self.can_fuse(node1, node2) and not self.will_fusion_create_cycle(
                    node1, node2
                ):
                    # speedup이 True인 경우 바로 Fusion
                    speedup = self.speedup_by_fusion(node1, node2)
                    if callable(speedup):
                        pending_fusions[node1] = (speedup, node1, node2)
                        pending_fusions[node2] = (speedup, node1, node2)
                        continue

                    if not speedup:
                        continue

                    fuse_two_nodes(node1, node2)

            # speedup이 True가 아니라 Callable인 경우는 미뤄놨던 연산들 조합이기 때문에 다시
            seen_pair_speedup_fn: OrderedSet[Callable[[], bool]] = OrderedSet()
            for is_speedup_fn, node_key1, node_key2 in pending_fusions.values():
                if is_speedup_fn in seen_pair_speedup_fn:
                    continue

                seen_pair_speedup_fn.add(is_speedup_fn)

                assert self.get_fused_node(node_key1) is node_key1
                assert self.get_fused_node(node_key2) is node_key2

                if is_speedup_fn() and not self.will_fusion_create_cycle(
                    node_key1, node_key2
                ):
                    fuse_two_nodes(node_key1, node_key2)

            nodes = sorted(fused_nodes, key=lambda x: x.min_order)
            nodes = self.topological_sort_schedule(nodes)
            self.prune_redundant_deps(nodes)
            return nodes

    def create_combo_kernel_nodes(self, num_ck_nodes: Optional[int] = None) -> None:
        """
        Groups parallel nodes
        """
        fused_nodes = OrderedSet(self.nodes)
        count = 0
        num_nodes_orig = len(self.nodes)
        log.debug("ComboKernels: Generating with num_ck_nodes = %s...", num_ck_nodes)
        for num, node_list in enumerate(
            ForeachKernelSchedulerNode.group_nodes_for_combo_kernels(self)
        ):
            node_list = ForeachKernelSchedulerNode.combinable_nodes(node_list)
            if len(node_list) < 2:
                continue
            if num_ck_nodes is not None and count > num_ck_nodes:
                break
            if not self.speedup_by_combo_kernel(node_list):
                log.debug("ComboKernels: Not speeding up %d-th group", num)
                continue
            count += 1
            enable_autotune = config.combo_kernels_autotune > 0
            group_snode = ForeachKernelSchedulerNode(
                node_list[0].scheduler,
                node_list,
                use_custom_partition_algo=True,
                enable_autotune=enable_autotune,
            )
            log.info(
                "ComboKernels: Combining %d nodes for %d-th group",
                len(node_list),
                num,
            )
            for node in node_list:
                fused_nodes.remove(node)
            fused_nodes.add(group_snode)
            self.name_to_fused_node.update(
                {n.get_name(): group_snode for n in group_snode.get_nodes()}
            )
        self.nodes = sorted(fused_nodes, key=lambda x: x.min_order)
        self.nodes = self.topological_sort_schedule(self.nodes)
        log.info(
            "Generated ComboKernel nodes: %d ComboKernels, totally %d -> %d nodes",
            count,
            num_nodes_orig,
            len(self.nodes),
        )
        self.prune_redundant_deps(self.nodes)

    def prune_redundant_deps(self, nodes: list[BaseSchedulerNode]) -> None:
        for node in nodes:
            node.prune_redundant_deps(self.name_to_fused_node)

    def get_possible_fusions(
        self, nodes: list[BaseSchedulerNode]
    ) -> list[tuple[BaseSchedulerNode, BaseSchedulerNode]]:
        """
        Helper to find all legal fusion opportunities, sorted by self.score_fusion()
        """
        
        possible_fusions = []
        seen = OrderedSet[tuple[BaseSchedulerNode, BaseSchedulerNode]]()
        
        def check_all_pairs(nodes: list[BaseSchedulerNode]) -> None:
            for node1_index, node1 in enumerate(nodes):
                for node2 in nodes[
                    node1_index + 1 : node1_index
                    + 1
                    + config.max_fusion_buffer_group_pairwise_attempts
                ]:
                    key = (node1, node2)
                    if key in seen:
                        continue
                    seen.add(key)

                    if self.can_fuse(node1, node2):
                        possible_fusions.append(key)
                    elif (node2.is_template() or node2.is_foreach()) and self.can_fuse(
                        node2, node1
                    ):
                        # foreach fusions and epilogue fusions are order dependent
                        possible_fusions.append((node2, node1))
     
        buffer_names_grouping = collections.defaultdict(list)
        for node in nodes:
            if self.unfusable_node(node):
                continue
            for buf in node.used_buffer_names():
                buffer_names_grouping[buf].append(node)
                
        for node_grouping in buffer_names_grouping.values():
            check_all_pairs(node_grouping)

        if config.aggressive_fusion:
            group_grouping = collections.defaultdict(list)
            for node in nodes:
                group = getattr(node, "group", None)
                if group:
                    group_grouping[group].append(node)
            for node_grouping in group_grouping.values():
                check_all_pairs(node_grouping)

        # 우선순위를 2-3단계로 divide한다.(굳이 이 과정이 필요한가? => mm연산같은 것은 나중에 하도록 하면 문제가 없지 않을까? mm연산 말고는 굳이 prioirty로 나누어야할 이유가 있나?)
        possible_fusions = self.get_possible_fusions_with_highest_priority(
            possible_fusions
        )
        
        # 가장 높은 우선순위를 가지는 groups 중에서도 가장 높은 점수를 가지는 fusion groups로 정렬한다.
        possible_fusions.sort(key=self.score_fusion_key, reverse=True)
        fusion_log.debug("found %d possible fusions", len(possible_fusions))
        return possible_fusions


#########################################################################################
    def get_possible_fusions2(
        self, nodes: list[BaseSchedulerNode]
    ) -> list[tuple[BaseSchedulerNode, BaseSchedulerNode]]:
        """
        Helper to find all legal fusion opportunities, sorted by self.score_fusion()
        """
        
        possible_fusions = []
        seen = OrderedSet[tuple[BaseSchedulerNode, BaseSchedulerNode]]()
        possible_fusions_map: dict[
        tuple[BaseSchedulerNode, BaseSchedulerNode],
        tuple[int, tuple[BaseSchedulerNode, BaseSchedulerNode, str]],
    ] = {}

        def check_all_pairs2(buf_name, nodes: list[BaseSchedulerNode]) -> None:
            for node1_index, node1 in enumerate(nodes):
                for node2 in nodes[
                    node1_index + 1 : node1_index
                    + 1
                    + config.max_fusion_buffer_group_pairwise_attempts
                ]:
                    # key = (node1, node2, buf_name)
                    key = (node1, node2)
                    
                    # vertical_fusion이 이미 있으면 priority를 0으로 한다.
                    if key in possible_fusions_map and possible_fusions_map[key][0] == 0:
                        continue
                    
                    # prologue fusion인 경우에는 skip
                    if isinstance(node2.node, ir.MultiTemplateBuffer):
                        continue
                    
                    # mm연산과 reduction 연산 간의 fusion도 불가능에 가까움
                    elif isinstance(node1.node, ir.MultiTemplateBuffer) and node2.is_reduction():
                        continue
                    elif self.can_fuse2(buf_name, node1, node2):
                        # self.fusion_map_cache에 저장되어있는 정보만을 possible_fusions에 저장
                        
                        # FusedSchedulerNode가 있는 경우르 대비하기 위함(cache_key에는 개별 op간의 fusion여부를 저장하기 때문이다.)
                        node1_in = None
                        node2_in = None
                        found1 = False
                        found2 = False
                        if isinstance(node1, FusedSchedulerNode) and isinstance(node2, FusedSchedulerNode):
                            # FusedSchedulerNode보면서 write_buffer로 쓰는 node가 있는지 확인하고 있으면 vertical 가능
                            # found1은 node1에서 vertical_fusion의 target을 잡은 경우 true가 된다.
                            # found1이 True가 아니라면 두 node는 horizontal fusion이기 때문에 input tile의 buffer name에 buf_name이 있는지 판단해서 target node를 선정한다.
                            # found2는 node2에서의 target node를 찾기 위한 boolean 값이다.

                            for op_node in node1.snodes:
                                if op_node.tile_info[0]['output_buf_name'] == buf_name:
                                    node1_in = op_node
                                    found1 = True
                            
                            # horizontal fusion인 경우 input_tile을 확인해야 함.(horizontal fusion일 때의 node1에서의 target을 찾는 알고리즘)
                            if not found1:
                                for op1_node in node1.snodes:
                                    for read_buf_name in op1_node.tile_info[0]['input_tile'].keys():
                                        if read_buf_name == buf_name:
                                            node1_in = op1_node
                                            found2 = True
                                            break
                                    if found2 :
                                        break
                            
                            found2 = False
                            for op2_node in node2.snodes:
                                for read_buf_name in op2_node.tile_info[0]['input_tile'].keys():
                                    if read_buf_name == buf_name:
                                        node2_in = op2_node
                                        found2 = True
                                        break
                                if found2 :
                                    break
                                    
                        elif isinstance(node1, FusedSchedulerNode) and not isinstance(node2, FusedSchedulerNode):
                            
                            for op_node in node1.snodes:
                                if op_node.tile_info[0]['output_buf_name'] == buf_name:
                                    node1_in = op_node
                                    found1 = True
                            
                            # horizontal fusion인 경우 input_tile을 확인해야 함.(horizontal fusion일 때의 node1에서의 target을 찾는 알고리즘)
                            if not found1:
                                for op1_node in node1.snodes:
                                    for read_buf_name in op1_node.tile_info[0]['input_tile'].keys():
                                        if read_buf_name == buf_name:
                                            node1_in = op1_node
                                            found2 = True
                                            break
                                    if found2 :
                                        break
                            
                            node2_in = node2
                        elif not isinstance(node1, FusedSchedulerNode) and isinstance(node2, FusedSchedulerNode):
                            node1_in = node1
                            
                            for op2_node in node2.snodes:
                                for read_buf_name in op2_node.tile_info[0]['input_tile'].keys():
                                    if read_buf_name == buf_name:
                                        node2_in = op2_node
                                        found2 = True
                                        break
                                if found2 :
                                    break
                                    
                        else:
                            node1_in = node1
                            node2_in = node2
                            if node1_in.tile_info[0]['output_tile'] == buf_name:
                                found1 = True
                        
                        # node1_in이 mm연산인 경우(horizontal fusion 불가능) 
                        # if node1_in is None:
                        #     continue
                        # else:
                            
                        # found1이 True이면 vertical_fusion
                        # found1이 False이면 horizontal fusion
                        current_priority = 0 if found1 else 1
                        
                        key_name = (node1_in.get_name(), node2_in.get_name())
                        if key_name not in self.fusion_map_cache or node1_in.get_name() not in self.fusion_map_cache[key_name]:
                            continue
                        shared_buf_name = self.fusion_map_cache[key_name][node1_in.get_name()][0]['same_buf_name']
                        item_to_store = (node1, node2, shared_buf_name)
                        
                        # 3. 우선순위 맵 업데이트
                        if key not in possible_fusions_map:
                            # 이 페어에 대한 첫 발견. 무조건 저장.
                            possible_fusions_map[key] = (current_priority, item_to_store)
                        else:
                            # 기존에 저장된 퓨전이 있음. 우선순위 비교.
                            existing_priority, _ = possible_fusions_map[key]
                            if current_priority < existing_priority:
                                # 새로 찾은 퓨전이 우선순위가 더 높음 ( 0 < 1 )
                                # (수직 퓨전이 기존의 수평 퓨전을 덮어씀)
                                possible_fusions_map[key] = (current_priority, item_to_store)
                        
                        # key2 = (node1, node2, self.fusion_map_cache[key_name][node1_in.get_name()][0]['same_buf_name'])
                        # possible_fusions.append(key2)
        
        buffer_names_grouping = collections.defaultdict(list)
        for node in nodes:
            if self.unfusable_node(node):
                continue
            for buf in node.used_buffer_names():
                buffer_names_grouping[buf].append(node)

        # 내가 원하는 fusion pass에서는 어떤 buffer를 기준으로 fusion되는지 알아야 한다.
        # 기존과는 다르게 buffer_name을 pair에서 넘겨줘야 함
        for buf_name, node_grouping in buffer_names_grouping.items():
            check_all_pairs2(buf_name, node_grouping)
        
        # 우선순위를 2-3단계로 divide한다.(굳이 이 과정이 필요한가? => mm연산같은 것은 나중에 하도록 하면 문제가 없지 않을까? mm연산 말고는 굳이 prioirty로 나누어야할 이유가 있나?)
        # possible_fusions = self.get_possible_fusions_with_highest_priority(
        #     possible_fusions
        # )
        
        # 가장 높은 우선순위를 가지는 groups 중에서도 가장 높은 점수를 가지는 fusion groups로 정렬한다.(다른 제약조건 없이 모든 pair를 다 출력한 경우 => 그런데 모든 pair를 할 수 있다는 보장 없음 -> PyTorch에서 사용하는 제약조건을 어느정도 사용)
        possible_fusions = [item_to_store for (priority, item_to_store) in possible_fusions_map.values()]
        
        possible_fusions.sort(key=self.score_fusion_key2, reverse=True)
        fusion_log.debug("found %d possible fusions", len(possible_fusions))
        #  여기에서는 FusedSchedulerNode가 완성된 경우도 들어감.
        return possible_fusions
    
#########################################################################################  
    
    
    def will_fusion_create_cycle(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """
        Finds whether there's a path from node1 to node2 (or vice-versa)
        caused indirectly by other fusions.
        """
        # since we are just returning boolean here, use slightly faster, unordered set
        visited = OrderedSet[FusedSchedulerNode]()

        def found_path(node: BaseSchedulerNode) -> bool:
            # only fused nodes can introduce new ancestors.
            if isinstance(node, FusedSchedulerNode) and node not in visited:
                visited.add(node)
                if node.get_operation_names().issubset(combined_ancestors):
                    # All fusion outputs are in ancestors of node1 and node2, thus
                    # cannot introduce new path:
                    #
                    # 1. if output is neither descendent of node1 or node2, the
                    #        output cannot introduce a path
                    # 2. due to [can_fuse]: if WLOG output is descendent of node1, it cannot be
                    #        on path(node1->node2), hence it cannot be ancestor of node2
                    # 3. due to [acyclic]: if WLOG output is descendent of node1, it cannot be
                    #        ancestor of node1
                    return False
                else:
                    # continue DFS of new ancestors introduced by the fusion
                    return bool(combined_names & node.ancestors) or any(
                        found_path(self.name_to_fused_node[n])
                        for n in node.ancestors - combined_ancestors
                    )
            return False

        # as above - use slightly faster, unordered set
        combined_names = (
            node1.get_operation_names()._dict.keys()
            | node2.get_operation_names()._dict.keys()
        )
        combined_ancestors = (
            node1.ancestors._dict.keys() | node2.ancestors._dict.keys()
        ) - combined_names
        cycle = any(found_path(self.name_to_fused_node[n]) for n in combined_ancestors)
        if cycle:
            WhyNoFuse(node1, node2)("will create cycle")
        return cycle

    def can_fusion_increase_peak_memory(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """
        Return true if fusing the two nodes can potentially increasing peak memory.

        The implementation is more like a heuristic since we don't really know if we are at peak
        or not when trying to fuse these two nodes. The order of nodes may change later which makes the
        peak memory estimation hard.

        Here is how we decide the LOWER BOUND of extra memory allocation if we fuse these 2 nodes:
        1. find all buffers read by each node with a single user. These buffers are supposed to
           be reused if we don't fuses these 2 nodes
        2. find the intersection of these buffers for the two node and sum the total buffer size.
           If we don't fuse these two nodes, we can at lease avoid this much memory allocation.
           Note that the extra memory allocation is not necessarily causing peak memory increase.
           This is just a heuristic.

        We return true only if the saving for fusion can not trade off the extra memory allocation.
        """

        from .codegen.wrapper import buffer_reuse_key

        def _find_single_user_inputs(
            node: BaseSchedulerNode,
        ) -> list[ir.Buffer]:
            output = []
            for rd in node.read_writes.reads:
                buf = self.name_to_buf.get(rd.name)
                if buf and len(buf.users) == 1 and buf.node.has_tensor_output():
                    output.append(buf.node)
            return output

        # Check inputs that can be potentially reused
        lhs_dep_nodes = _find_single_user_inputs(node1)
        rhs_dep_nodes = _find_single_user_inputs(node2)

        lhs_reuse_keys = OrderedSet(buffer_reuse_key(buf) for buf in lhs_dep_nodes)
        rhs_reuse_keys = OrderedSet(buffer_reuse_key(buf) for buf in rhs_dep_nodes)

        common_reuse_keys = lhs_reuse_keys.intersection(rhs_reuse_keys)

        memory_overhead = 0
        for key in common_reuse_keys:
            try:
                memory_overhead += int(key[2])
            except ValueError:
                # not an integer. Fallback is to fuse
                return False

        bw_saving = self.score_fusion_memory(node1, node2)

        # The factor 32 here is quite arbitrary.
        if V.graph.sizevars.statically_known_gt(memory_overhead, 32 * bw_saving):
            return True
        return False

    def are_long_distant_nodes(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """
        This function prevents fusion for nodes that can increase memory
        footprint. This problem is more common in horizontal fusion, where nodes
        that are far apart in the original order get fused, lengthening the live
        intervals of tensors. This is very evident in models with activation
        checkpointing, where the recomputed nodes from different checkpointed
        regions get fused and significantly increase the memory footprint.

        The current attempt is a quick, possibly hacky, heuristic to prevent the
        fusion of nodes that are far away in the original order.

        A better but difficult to implement heurisitic would be to use live
        intervals of the buffers, find region of peak pressure in the original
        program and prevent fusion that crosses that peak region. We might need
        special care or good approximation in this implementation, as fusion of
        node changes live intervals, and re-computing live intervals and peak
        memory after each fusion can introduce large compilation overhead.
        """
        proximity_score = max(
            abs(node1.min_order - node2.max_order),
            abs(node2.min_order - node1.max_order),
        )
        return proximity_score > 64

    def decide_fusion_fail_reason(
        self,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        common_buf_names: Union[tuple[str], OrderedSet[str]],
    ) -> str:
        """
        Try to decide reasons why fusion fail due to no shared memory even though
        there are common buffers.
        """
        reasons = {}
        node1_name2dep = {dep.name: dep for dep in node1.read_writes.reads_and_writes()}
        node2_name2dep = {dep.name: dep for dep in node2.read_writes.reads_and_writes()}

        for buf_name in common_buf_names:
            buf = V.graph.get_buffer(buf_name)
            lhs_dep = node1_name2dep[buf_name]
            rhs_dep = node2_name2dep[buf_name]

            if not isinstance(lhs_dep, MemoryDep) or not isinstance(rhs_dep, MemoryDep):
                reasons[buf_name] = (
                    f"not MemoryDep: {type(lhs_dep)} v.s. {type(rhs_dep)}"
                )
                continue

            if lhs_dep.get_numel() != rhs_dep.get_numel():
                reasons[buf_name] = (
                    f"different numel: {lhs_dep.get_numel()} v.s. {rhs_dep.get_numel()}"
                )
                continue

            # same numel but different MemoryDep.size. Should be broadcasting
            if sympy_product(lhs_dep.size) != sympy_product(rhs_dep.size):
                reasons[buf_name] = "broadcast"
                continue

            lhs_off = lhs_dep.get_offset()
            rhs_off = rhs_dep.get_offset()
            if lhs_off != rhs_off:
                # One example is in transformer, we use a concatenated linear layer
                # to project Q/K/V and then split the result. The 3 splits will
                # point to the same buffer with different offsets.
                reasons[buf_name] = f"different offset: {lhs_off} v.s. {rhs_off}"
                continue

            if (
                lhs_dep.normalize_with_stride_order()
                == rhs_dep.normalize_with_stride_order()
            ):
                reasons[buf_name] = f"Mismatch loop orders: {lhs_dep} v.s. {rhs_dep}"
                continue

            # Add more rules here
            layout_str = ""
            if not isinstance(buf, ir.TorchBindObject):
                layout_str = f"Layout: {buf.layout}"
            reasons[buf_name] = (
                f"Unknown reason: {lhs_dep} v.s. {rhs_dep}. {layout_str}"
            )

        return str(reasons)

    def shared_data_after_reordering_loop(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> int:
        """
        Right now just greedily reorder the loop of node1 to be compatible with node2,
        but ideally we should have some heuristics to reorder the loop for node2
        to be compatible with node1 if that's more efficient.
        """

        # TODO Don't do loop reordering for CPU for now.
        # Should debug more why it does not work for CPU codegen
        if not config.loop_ordering_after_fusion or any(
            n.is_cpu() for n in [node1, node2]
        ):
            return 0

        node1_buffer_names = node1.read_writes.buffer_names()
        node2_buffer_names = node2.read_writes.buffer_names()
        # Fast path: no common buffers.
        common_buffer_names = node1_buffer_names & node2_buffer_names
        if not common_buffer_names:
            return 0

        node1_name2dep = {dep.name: dep for dep in node1.read_writes.reads_and_writes()}
        node2_name2dep = {dep.name: dep for dep in node2.read_writes.reads_and_writes()}

        # Find the commons buffers that has different loop orders
        candidates = []
        for buffer_name in common_buffer_names:
            lhs_dep = node1_name2dep[buffer_name]
            rhs_dep = node2_name2dep[buffer_name]
            if (
                lhs_dep.normalize_with_stride_order()
                == rhs_dep.normalize_with_stride_order()
            ):
                candidates.append(
                    (
                        V.graph.sizevars.size_hint(lhs_dep.get_numel(), fallback=0),
                        lhs_dep,
                        rhs_dep,
                    )
                )

        if len(candidates) == 0:
            return 0

        # Pick the largest buffer to guide the loop reordering
        _numel, lhs_dep, rhs_dep = max(candidates, key=operator.itemgetter(0))

        if not isinstance(lhs_dep, MemoryDep) or not isinstance(rhs_dep, MemoryDep):
            return 0

        if lhs_dep.num_vars != rhs_dep.num_vars:
            # this can happen due to we don't merge loops.
            # We can not do loop reordering in this case right now
            # Simply returning true if the two Deps are the same after
            # normalization (merging loops)
            if lhs_dep.normalize() == rhs_dep.normalize():
                return self.dep_size_hint(lhs_dep)
            return 0

        # Only reorder loops for pointwise for now
        if not node1.is_reduction():
            node1.reorder_loops_by_dep_pair(lhs_dep, rhs_dep)
        elif not node2.is_reduction():
            node2.reorder_loops_by_dep_pair(rhs_dep, lhs_dep)
        else:
            loop_ordering_log.debug(
                "Don't reorder loops since both nodes are reductions: %s v.s. %s",
                node1.get_name(),
                node2.get_name(),
            )

        return self.score_fusion_memory(node1, node2)

    def unfusable_node(self, node: BaseSchedulerNode) -> bool:
        """
        Is this node unfusable under any conditions.
        """
        return (
            isinstance(node, (ExternKernelSchedulerNode, NopKernelSchedulerNode))
            and not node.is_template()
            and not is_output_of_multi_outputs_template(node.node)
        )

    def check_prologue_fusion_heuristics_fusable(
        self,
        prologue_node: BaseSchedulerNode,
        template_node: BaseSchedulerNode,
        why: WhyNoFuse,
    ) -> bool:
        """
        Heuristics to avoid benchmarking predictably slow prologue fusions
        """
        # user opt into more aggressive prologue fusion, dont use heuristics
        if prologue_node.get_operation_names() <= V.graph.invoke_quant_ops:
            return True

        read_bytes = prologue_node.get_read_buffer_sizes()
        write_bytes = prologue_node.get_write_buffer_sizes()

        # Initially, only do fusions which will result in fewer memory accesses inside of the template to avoid
        # potential bad cache behavior and shared memory use.
        # we also want to avoid benchmarking reliably unprofitable fusions like downcasts from fp32 -> fp16 inside kernel.
        # allowing gathers by allowing increasing write_bytes by small factor
        # TODO - make configurable per input, for instance, bias can fuse fp32 -> fp16 profitably

        BYTES_THRESHOLD_MULTIPLIER = 1.1
        if read_bytes > (write_bytes * BYTES_THRESHOLD_MULTIPLIER):
            why("prologue fusion will not increase amount of bytes read in kernel")
            return False

        # we want to avoid attempting to fuse predictably unprofitable prologues
        # such as increasing the unaligned reads or writes.
        # TODO - would be nice to generalize this, however, we would need more explicit
        # knowledge of memory access patterns in the TritonTemplate in order to know
        # the stride order to check alignment.
        origins = tuple(
            e.target
            for n in prologue_node.get_nodes()
            if n.node is not None
            for e in n.node.get_origins()
            if e.op == "call_function"
        )
        if origins == (torch.ops.aten.constant_pad_nd.default,):
            why(
                "prologue fusion will not increase attempt to fuse in padding bc it increases unaligned reads"
            )
            return False

        def low_prec_fp(dtype: torch.dtype) -> bool:
            return dtype.itemsize <= 2 and dtype.is_floating_point

        if (
            low_prec_fp(template_node.get_template_node_or_throw().dtype)
            and not prologue_node.can_codegen_in_low_precision()
        ):
            why(
                "prologue fusion that must be upcast to fp32 not profitable for low precision templates"
            )
            return False

        return True
   
    def can_fuse(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        """
        Determine if it is possible to combine node1 and node2 into a
        single fused node.
        """
        if config.disable_can_fuse :
            return True
        
        
        if node1 is node2:
            return False

        why = WhyNoFuse(node1, node2)

        if node1.is_template() and self.get_backend(
            node1.get_device()
        ).can_fuse_multi_outputs_template(node1, node2):
            return True

        if isinstance(node1, GroupedSchedulerNode) or isinstance(
            node2, GroupedSchedulerNode
        ):
            why("grouped node must not be fused with other nodes")
            return False
        if (
            isinstance(node1, (ExternKernelSchedulerNode, NopKernelSchedulerNode))
            and not node1.is_template()
        ):
            why("node1 is extern or nop")
            return False
        if (
            isinstance(node2, (ExternKernelSchedulerNode, NopKernelSchedulerNode))
            and not node2.is_template()
        ):
            why("node2 is extern or nop")
            return False

        if node2.get_operation_names() & node1.ancestors:
            why("node1 must go before node2")
            return False

        if node2.is_template():
            if not config.prologue_fusion:
                why("prologue fusion turned off")
                return False

            if node1.is_reduction() or node1.is_template():
                why("prologue fusion only supported for pointwise nodes")
                return False

            template = node2.get_template_node_or_throw()
            if not isinstance(template, ir.TritonTemplateBuffer):
                why("prologue fusion only supported for TritonTemplates")
                return False

            allowed_prologue_inps = template.get_allowed_prologue_inps()

            unsupported_prologue_args = (
                OrderedSet(inp.get_name() for inp in template.inputs)
                - allowed_prologue_inps
            )

            if node1.get_buffer_names() & unsupported_prologue_args:
                why("prologue fusion not implemented for kernel for these inputs")
                return False

            if node1.has_aliasing_or_mutation() or node1.has_aliasing_or_mutation():
                why("template prologue can only fuse functional pointwise nodes")
                return False

            prologue_nodes = node1.get_nodes()
            for node in prologue_nodes[:-1]:
                node_outs = node.get_outputs()
                for out in node_outs:
                    if not all(user.node in prologue_nodes for user in out.users):
                        why("template prologue can only fuse nodes with a single use")
                        return False

            template_snodes = (
                [node2]
                if not isinstance(node2, FusedSchedulerNode)
                else [n for n in node2.snodes if n.is_template()]
            )
            assert len(template_snodes) == 1
            template_snode = template_snodes[0]

            if not (
                len(prologue_nodes[-1].outputs) == 1
                and len(prologue_nodes[-1].outputs[0].users) == 1
                and prologue_nodes[-1].outputs[0].users[0].node is template_snode
            ):
                why(
                    "template prologue can only fuse nodes with a single use into template"
                )
                return False

            if not self.check_prologue_fusion_heuristics_fusable(node1, node2, why):
                return False

        if node1.is_template() and (
            node2.has_aliasing_or_mutation()
            or node2.is_reduction()
            or not config.epilogue_fusion
        ):
            why("template epilogue not satisfied")
            return False

        if (node1.get_buffer_names() & V.graph.no_fuse_buffer_names) or (
            node2.get_buffer_names() & V.graph.no_fuse_buffer_names
        ):
            why("fusion for buffer explicit disabled")
            return False

        device = node1.get_device()
        device2 = node2.get_device()
        if device != device2:
            why("device mismatch (%s vs %s)", device, device2)
            return False
        del device2

        shared_data_score = self.score_fusion_memory(node1, node2)
        if (
            shared_data_score < config.score_fusion_memory_threshold
            and config.loop_ordering_after_fusion
        ):
            shared_data_score = self.shared_data_after_reordering_loop(node1, node2)

        if loop_ordering_log.isEnabledFor(logging.DEBUG):
            loop_ordering_log.debug(
                "%s and %s has %s shared data",
                node1.get_name(),
                node2.get_name(),
                shared_data_score,
            )
        
        # reordering하고도 다르다면 : read, write dependencies가 1:1이 아니거나 loop-index가 다르다는 것을 의미 
        # 아예 처음부터 하나하나 구현하는게 너무 어려웠음. 최대한 PyTorch 컴파일러 환경을 이용하고 싶음.
        if shared_data_score == 0:
            print(node1, node2, "not 1:1 mapping or mismatch loop-index")

        
        
        
        if not V.choices.can_fuse(self, node1, node2, shared_data_score):
            return False
        
        if node1.get_operation_names() & node2.ancestors:
            # node2 depends on node1 outputs
            return (
                self.can_fuse_vertical(node1, node2)
                and V.choices.can_fuse_vertical(self, node1, node2, shared_data_score)
                and self.get_backend(device).can_fuse_vertical(node1, node2)
            )
        else:  # nodes don't depend on each other, but may have common reads
            
            return V.choices.can_fuse_horizontal(
                self, node1, node2, shared_data_score
            ) and self.get_backend(device).can_fuse_horizontal(node1, node2)
            
############################################################################################
    def can_fuse2(self, buf_name, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        """
        Determine if it is possible to combine node1 and node2 into a
        single fused node.
        """
        if config.disable_can_fuse :
            return True
        
        if node1 is node2:
            return False

        why = WhyNoFuse(node1, node2)

        if node1.is_template() and self.get_backend(
            node1.get_device()
        ).can_fuse_multi_outputs_template(node1, node2):
            return True

        if isinstance(node1, GroupedSchedulerNode) or isinstance(
            node2, GroupedSchedulerNode
        ):
            why("grouped node must not be fused with other nodes")
            return False
        if (
            isinstance(node1, (ExternKernelSchedulerNode, NopKernelSchedulerNode))
            and not node1.is_template()
        ):
            why("node1 is extern or nop")
            return False
        if (
            isinstance(node2, (ExternKernelSchedulerNode, NopKernelSchedulerNode))
            and not node2.is_template()
        ):
            why("node2 is extern or nop")
            return False

        if node2.get_operation_names() & node1.ancestors:
            why("node1 must go before node2")
            return False

        # 일단 prologue fusion OFF
        # if node2.is_template():
        #     return False

        # if node1.is_template() and (
        #     node2.has_aliasing_or_mutation()
        #     or node2.is_reduction()
        #     or not config.epilogue_fusion
        # ):
        #     why("template epilogue not satisfied")
        #     return False

        # if (node1.get_buffer_names() & V.graph.no_fuse_buffer_names) or (
        #     node2.get_buffer_names() & V.graph.no_fuse_buffer_names
        # ):
        #     why("fusion for buffer explicit disabled")
        #     return False

        device = node1.get_device()
        device2 = node2.get_device()
        if device != device2:
            why("device mismatch (%s vs %s)", device, device2)
            return False
        del device2

        # shared_data_score = self.score_fusion_memory2(node1, node2)
        shared_data_score = self.score_fusion_memory(node1, node2)
        if (
            shared_data_score < config.score_fusion_memory_threshold
            and config.loop_ordering_after_fusion
        ):
            shared_data_score = self.shared_data_after_reordering_loop(node1, node2)

        if loop_ordering_log.isEnabledFor(logging.DEBUG):
            loop_ordering_log.debug(
                "%s and %s has %s shared data",
                node1.get_name(),
                node2.get_name(),
                shared_data_score,
            )

        # 만약 producer의 출력을 consumer에서 여러번 read하는 형식이 나오게되면 이 경우는 각각에 대해서 tiling을 해야하는 건가?
        
        
        # fusion이 peak memory를 증가시키는지 확인함. 혹은 shared_data_score가 0인 경우에 reduction 연산이 있는 경우에 index mismatching으로 못하게 함.
        # if not V.choices.can_fuse(self, node1, node2, shared_data_score):
        #     return False

        # 실제로 vertical, horizontal fusion을 확인하는 곳은 아래
        # vertical fusion일 때는 producer, consumer의 tile shape을 비교하고(input_output_tile_with_gridSize)
        # horizontal fusion일 때는 두 op의 input tile shape을 비교하는 형식으로 하면 될 듯?(common_input_tile)
        # 이 부분에서 Triton backend가 만들 수 있는지 numel을 보고 판단하는 can_fuse_vertical을 수행하기 때문에 이 부분을 바꿔야할 것으로 보인다.
        # 내부에서 node1, node2의 tile shape info를 갱신해야한다.
        
        # 가능한 모든 pair를 저장해놓는다. 나중에 FusedSchedulerNode 후에도 사용할 수 있도록
        # buf4를 사용하는 모든 op들과의 fusion여부를 확인하기 때문에 op4와 fusion되는 것은 vertical이지만 나머지의 경우에는 horizontal fusion이 된다.
        
        
        # 이 때 node1, node2는 FusedSchedulerNode가 될 수 있음. 확인해야 함. 
        # FusedSchedulerNode안의 op중에 buf_name을 write하는 op가 있는지 확인해야 함. node2가 FusedSchedulerNode라면 그것 또한 tile_info 돌면서 read buf중에 있는지 확인해야 함.
        
        # node1, node2가 FusedSchedulerNode라면 snodes안에 fusion된 node들이 들어있을 것임.
        # 그냥 single node라고 한다면 그냥 node1.tile_info로 확인 가능
        node1_in = None
        node2_in = None
        if isinstance(node1, FusedSchedulerNode) and isinstance(node2, FusedSchedulerNode):
            # FusedSchedulerNode보면서 write_buffer로 쓰는 node가 있는지 확인하고 있으면 vertical 가능
            # found1은 node1에서 vertical_fusion의 target을 잡은 경우 true가 된다.
            # found1이 True가 아니라면 두 node는 horizontal fusion이기 때문에 input tile의 buffer name에 buf_name이 있는지 판단해서 target node를 선정한다.
            # found2는 node2에서의 target node를 찾기 위한 boolean 값이다.
            found1 = False
            found2 = False
            # 먼저 node1의 node중에서 어떤 node가 vertical fusion target이 되는지 확인
            for op_node in node1.snodes:
                if op_node.tile_info[0]['output_buf_name'] == buf_name:
                    node1_in = op_node
                    found1 = True
            
            # horizontal fusion인 경우 input_tile을 확인해야 함.(horizontal fusion일 때의 node1에서의 target을 찾는 알고리즘)
            # mm연산이 나오면 None으로 return
            if not found1:
                for op1_node in node1.snodes:
                    # if op1_node.tile_info[0]['input_tile'] is None:
                    #     continue
                    # else:
                    for read_buf_name in op1_node.tile_info[0]['input_tile'].keys():
                        if read_buf_name == buf_name:
                            node1_in = op1_node
                            found2 = True
                            break
                    if found2 :
                        break
            
            found2 = False
            for op2_node in node2.snodes:
                
                for read_buf_name in op2_node.tile_info[0]['input_tile'].keys():
                    if read_buf_name == buf_name:
                        node2_in = op2_node
                        found2 = True
                        break
                if found2 :
                    break
                    
        elif isinstance(node1, FusedSchedulerNode) and not isinstance(node2, FusedSchedulerNode):
            found1 = False
            found2 = False
            for op_node in node1.snodes:
                if op_node.tile_info[0]['output_buf_name'] == buf_name:
                    node1_in = op_node
                    found1 = True
            
            # horizontal fusion인 경우 input_tile을 확인해야 함.(horizontal fusion일 때의 node1에서의 target을 찾는 알고리즘)
            if not found1:
                for op1_node in node1.snodes:
                    for read_buf_name in op1_node.tile_info[0]['input_tile'].keys():
                        if read_buf_name == buf_name:
                            node1_in = op1_node
                            found2 = True
                            break
                    if found2 :
                        break
            
            node2_in = node2
        elif not isinstance(node1, FusedSchedulerNode) and isinstance(node2, FusedSchedulerNode):
            node1_in = node1
            
            found2 = False
            for op2_node in node2.snodes:
               
                for read_buf_name in op2_node.tile_info[0]['input_tile'].keys():
                    if read_buf_name == buf_name:
                        node2_in = op2_node
                        found2 = True
                        break
                if found2 :
                    break
                
        else:
            node1_in = node1
            node2_in = node2
    

        # None이 나왔다는 것은 mm연산이 node1_in에 있다는 거임
        # if node1_in is None:
        #     return False
        
        # vertical fusion이 되는 경우    
        if node1.get_operation_names() & node2.ancestors and node1_in.tile_info[0]['output_buf_name'] == buf_name:
            return (
                # vertical fusion 간에는 op1의 output tile shape과 op2의 input tile shape의 교집합을 구한다.
                self.can_fuse_vertical(node1, node2) and 
                self.checking_fuse_vertical(node1_in, node2_in, buf_name)
            )
        
        # mm연산에서의 horizontal fusion은 현재 불가능(현재 input tile shape에 대해서는 propagation이 불가능함으로)
        # 위에서 mm연산에 대한 epilogue fusion도 모두 수행하기 때문에 elif문으로 오게되면 horizontal을 의미함.
        # elif node1_in.is_template():
        #     return False

        # horizontal fusion 간에는 해당 buffer를 가지는 common input tile shape을 뽑아낸다.
        # 원래 PyTorch에서는 의존성을 검사해서 vertical이 가능한 것을 골랐는데 나는 명확하게 vertical, horizontal을 구별하려다 보니 오류가 생김.
        else : 
            return (
                V.choices.can_fuse_horizontal(self, node1, node2, shared_data_score) and 
                not node1.get_operation_names() & node2.ancestors and
                self.checking_fuse_horizontal(node1_in, node2_in, buf_name)
            )
        
        
    # output buffer를 비교해서 가능한지만 비교
    def checking_fuse_vertical(self, node1, node2, buf_name):
        
        cache_key = (node1.get_name(), node2.get_name())
        # 이렇게 사용하기 위해서는 pair로 저장해놨을 때 사용한 정보를 다시 각 node.tile_info에 저장하는 과정을 수행해야 함.
        results = self.comparing_input_output_tile(node2.get_name(), node1.get_name(), node2.tile_info, node1.tile_info, buf_name)
        
        print("vertical_fusion++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++", cache_key)
        
        
        # results로 나온 결과들을 각각의 node의 tile_info에 update해야 함.
        # 여기에서 self.for_fusion_group을 보면서 이미 해당하는게 있는 경우에는 해당 정보를 통해서 전체 propagation해야 함.
        # propagation 과정을 어떤 식으로 할지는 잘 설계해봐야 함.
        # vertical, horizontal 모두 같은 방식으로 수행! 즉, 하나만 잘 로직을 짜면 general하게 사용가능!
        
        # 그리고 propagation이 되는 경우에 tile_info 정보를 저장해야하니까 실제로 propagation이 valid한 경우에만
        # 하는 걸로! 그 전에는 따로 tuple에 저장해놓고 propagation 수행
        
        # 만약 results의 결과가 없으면 reused tile shape이 없다는 의미로 생각
        # 해당 구역에서는 실제로 fusion을 할지에 대한 여부가 아니라 가능한지의 여부만을 확인
        if results :
            # 위에서 만들어진 results를 저장
            # 단, 나중에 한번 iteration이 돌고 fusion group이 만들어질 때는 실제로 정보를 갱신해야지 node1, node2의 tile_info가 바뀐다.
            self.fusion_map_cache[cache_key] = results
            return True
        
        return False
        
    # input buffer를 비교해서 가능한지만 비교
    def checking_fuse_horizontal(self, node1, node2, buf_name):
        
        #fusion 자체는 orig_node1,2로 하게 되고 node1, node2는 모두 fusedSchedulrNode 내부에서 실제로 propagation되는 지점을 의미한다.
        cache_key = (node1.get_name(), node2.get_name())
        
        # nodeA가 nodeB의 조상인지 확인해야 함. 만약 조상/자손 관계가 되면 fusion 못함
        # 중간에 sequential하게 수행되어야하는 node가 생길 수 있기 때문에
        # fused_node1 = self.get_fused_node3(node1)
        # fused_node2 = self.get_fused_node3(node2)
        
        # node1_names = fused_node1.get_operation_names()
        # node2_names = fused_node2.get_operation_names()
        # if node1_names & fused_node2.ancestors or node2_names & fused_node1.ancestors:
        #     print(node1_names, node2_names, "skip horizontal fusion!")
        #     return False
        
        results = self.comparing_input_input_tile(node1.get_name(), node2.get_name(), node1.tile_info, node2.tile_info, buf_name)
        
        print("vertical_fusion++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++", cache_key)
        
        if results:
            self.fusion_map_cache[cache_key] = results
            return True
        
        return False
##################################################################################################    
    
    def can_fuse_vertical(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """
        Check if it is legal to fuse a consumer (node2) into a producer (node1).

        We can fuse them if all the reads of node2 either match
        corresponding writes in node1, or are written by nodes that can
        be scheduled before the fusion of node1 and node2.
        """
        node1_buf_names = node1.get_buffer_names()
        why = WhyNoFuse(node1, node2)
        remaining_deps_by_name: dict[str, list[Dep]] = defaultdict(list)

        # node2보다 이전에 수행되어야하는 종속성 추가
        for dep in node2.unmet_dependencies:
            name = self.mutation_renames.get(dep.name, dep.name)
            if isinstance(dep, WeakDep) and self.fusable_weak_dep(dep, node1, node2):
                continue
            remaining_deps_by_name[name].append(dep)

        for cd in node1.read_writes.writes:
            if not isinstance(cd, MemoryDep):
                continue
            remaining = remaining_deps_by_name.get(
                self.mutation_renames.get(cd.name, cd.name)
            )
            if remaining:
                for rd in remaining:
                    if self.fusable_read_and_write(rd, cd):
                        remaining.remove(rd)

        remaining_deps = OrderedSet(
            dep.name
            for dep in itertools.chain.from_iterable(remaining_deps_by_name.values())
        )
        if not config.turn_on_my_fusion_pass:
            if remaining_deps & node1_buf_names:
                # MemoryDeps didn't match and read different locations of the same buffer.
                # Examples here include:
                #   - MemoryDep("foo", x) != MemoryDep("foo", x + 1)
                #   - MemoryDep("foo", x) != StarDep("foo")
                why("memory deps did not match")
                # print(node1, node2, remaining_deps, node1_buf_names, "memory deps did not match")
                return False

        node1_op_names = node1.get_operation_names()
        for name in remaining_deps:
            op_name = self.name_to_buf[name].defining_op_name()
            if node1_op_names & self.name_to_fused_node[op_name].ancestors:
                why("intermediate nodes between node1 & node2")
                # print(node1, node2, "intermediate_nodes between node1, node2")
                return False

        return True

    def fusable_weak_dep(
        self, weak_dep: WeakDep, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        if weak_dep.name not in node1.get_buffer_names():
            return False

        # A weak dep can be fused if and only if the fused operation acts inplace
        # on the buffer being mutated. i.e. the same index is being read then mutated
        mutating_writes = [
            write
            for write in node2.read_writes.writes
            if write.name == weak_dep.mutating_buf
        ]
        if len(mutating_writes) != 1:
            return False
        write = mutating_writes[0]
        assert isinstance(write, MemoryDep)

        if free_symbol_is_type(write.index, SymT.TMP):
            return False

        real_name = self.mutation_real_name[weak_dep.mutating_buf]
        relevant_reads = [
            read for read in node1.read_writes.reads if read.name == real_name
        ]
        return all(
            isinstance(read, MemoryDep)
            and not free_symbol_is_type(read.index, SymT.TMP)
            and read.index == write.index
            and read.size == write.size
            for read in relevant_reads
        )

    # StarDep doesn't match MemoryDep, different indices don't match
    # However, broadcasting sometimes strips dimensions, and if that's the case
    # we still can match unmet dep
    # if there's indirect indexing, don't match it
    def fusable_read_and_write(self, read: Dep, write: MemoryDep) -> bool:
        if isinstance(read, MemoryDep):
            read_name = self.mutation_renames.get(read.name, read.name)

            if (
                read_name != write.name
                or free_symbol_is_type(read.index, SymT.TMP)
                or free_symbol_is_type(write.index, SymT.TMP)
            ):
                return False
            
            
            if config.loop_ordering_after_fusion and read.num_vars != write.num_vars:
                # Need merge loops if we do loop ordering after fusion since
                # we have not merged the loops yet when creating the scheduler
                # nodes.
                read = read.normalize()
                write = write.normalize()
            
            
            return (
                read.index == write.index
                and len(read.size) >= len(write.size)
                and read.size[: len(write.size)] == write.size
                )
        elif isinstance(read, StarDep):
            read_name = self.mutation_renames.get(read.name, read.name)
            write_name = self.mutation_renames.get(write.name, write.name)
            if (
                read.mode == write.mode
                and write.mode is not None
                and read_name == write_name
            ):
                return True
        return False

    def dep_size_hint(self, dep: Dep) -> int:
        res = 0
        if dep not in self.__dep_size_hint_cache:
            try:
                if not dep.has_unbacked_symbols():
                    res = dep.numbytes_hint()
            except KeyError:
                # In at least one test (test/inductor/test_torchbind.py) we
                # create a StarDep that doesn't exist in the graph and calling
                # `has_unbacked_symbols()` throws an error.
                pass
            self.__dep_size_hint_cache[dep] = res
        else:
            res = self.__dep_size_hint_cache[dep]
        return res

    def score_fusion_memory(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> int:
        """
        The first term in our fusion score that estimates number of saved
        memory operations.
        """
        node1_dep_len = len(node1.read_writes.reads) + len(node1.read_writes.writes)
        node2_dep_len = len(node1.read_writes.reads) + len(node2.read_writes.writes)

        # optimization: iter over smaller set
        if min(node1_dep_len, node2_dep_len) * 4 < max(node1_dep_len, node2_dep_len):
            if node1_dep_len > node2_dep_len:
                tmp = node1
                node1 = node2
                node2 = tmp

            deps = [
                dep
                for dep in node1.read_writes.reads | node1.read_writes.writes
                if dep in node2.read_writes.reads or dep in node2.read_writes.writes
            ]

            return sum(self.dep_size_hint(dep) for dep in deps)

        common_memory_deps = (node1.read_writes.reads | node1.read_writes.writes) & (
            node2.read_writes.reads | node2.read_writes.writes
        )
        return sum(self.dep_size_hint(dep) for dep in common_memory_deps)

###################################################################################################################        
    def score_fusion_memory2(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> int:
        """
        The first term in our fusion score that estimates number of saved
        memory operations.
        """

        # and로 비교를 하게 되면 index까지 같은 객체만을 같은 buffer로 보기 때문에 buf_name과 tile을 비교하는 나의 알고리즘으로는 정확한 dependency가 나오지 않을 수 있다.
        node1_names = {dep.name for dep in (node1.read_writes.reads | node1.read_writes.writes)}
        node2_names = {dep.name for dep in (node2.read_writes.reads | node2.read_writes.writes)}
        
        common_buffer_names = node1_names & node2_names
        
        all_deps = node1.read_writes.reads | node1.read_writes.writes | node2.read_writes.reads | node2.read_writes.writes
        
        dep_map = {}
        for dep in all_deps:
            # 아직 맵에 없는 이름일 경우에만 추가하여 대표 객체로 사용
            if dep.name not in dep_map:
                dep_map[dep.name] = dep

        # 4. 공통 버퍼 이름들을 순회하며, 맵에서 해당 객체를 찾아 점수를 합산합니다.
        total_score = sum(
            self.dep_size_hint(dep_map[name])
            for name in common_buffer_names
            if name in dep_map  # 혹시 모를 Key-Error 방지
        )
        
        return total_score
    
    # youngus define
    # 이 방식대로 score를 구하면 퓨전 그룹이 잘게 쪼개질 수록 더 score가 커질 수 있기 때문에 실제 traffic을 보여주지는 못할 수 있음.
    
    def saved_memory_score_for_fusionGroup(self, nodes):
        
        fused_node = []
        for node in nodes:
            if isinstance(node, FusedSchedulerNode):
                print(node)
                fused_node.append(node)
        
        print("=================================================")
        
        horizontal_score = 0
        vertical_score = 0
        
        buffer_writer_map: Dict[str, BaseSchedulerNode] = {} # 버퍼 작성자 추적
        all_buffer_deps_map: Dict[str, MemoryDep] = {} # 대표 MemoryDep 저장 (SizeHint 계산용)

        for group in nodes: # nodes 리스트는 퓨전 완료 후의 모든 FusedSchedulerNode와 BaseSchedulerNode를 포함
            # 그룹 내 실제 연산 노드(들) 가져오기
            nodes_to_scan = group.snodes if isinstance(group, FusedSchedulerNode) else [group]

            for snode in nodes_to_scan:
                # 쓰기(Writes) 정보 처리: 작성자 맵과 대표 의존성 맵 업데이트 (쓰기 우선)
                for write_dep in snode.read_writes.writes:
                    # MemoryDep 타입이고 이름이 있는지 확인
                    if isinstance(write_dep, MemoryDep) and write_dep.name:
                        buf_name = write_dep.name
                        # 이 버퍼를 쓰는 그룹(group) 기록
                        buffer_writer_map[buf_name] = group
                        # 대표 의존성 객체 맵 업데이트 (쓰기 객체를 우선적으로 저장)
                        all_buffer_deps_map[buf_name] = write_dep

                # 읽기(Reads) 정보 처리: 대표 의존성 맵 업데이트 (쓰기 객체가 없었을 경우 대비)
                for read_dep in snode.read_writes.reads:
                    # MemoryDep 타입이고 이름이 있는지 확인
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        buf_name = read_dep.name
                        # 이 버퍼 이름이 아직 대표 객체 맵에 없고 (쓰기 객체가 없었고)
                        # 다른 읽기 객체도 아직 저장되지 않았다면, 이 읽기 객체를 대표로 저장
                        if buf_name not in all_buffer_deps_map:
                            all_buffer_deps_map[buf_name] = read_dep
        
        # 수평 절약 중복 방지용(만약 arg_1을 공통으로 group1, group2 ,group3 그룹에서 쓰는데 나의 알고리즘에서 하나의 그룹으로 합치면 파이토치는 arg_1에 대해서 horizontal score를 3번 더한다.
        # 나의 알고리즘의 경우 하나의 큰 그룹으로 병합했기 때문에 horizontal score를 1번 더한다. 오류 발생...)
        counted_horizontal_buffers = set()
        
        #각각의 fusedSchedulerNode를 순회하면서 얼마나 saved memory를 했는지를 연산
        for node_group in fused_node:
            all_reads_in_group = set()
            all_writes_in_group = set()
            write_dep_map = {}
            
            for snode in node_group.snodes:
                current_reads = {dep for dep in snode.read_writes.reads}
                current_writes = {dep for dep in snode.read_writes.writes}
                all_reads_in_group.update(current_reads)
                all_writes_in_group.update(current_writes)
                # write된 buffer size를 기준으로 size를 더해 줌.
                for dep in current_writes:
                    write_dep_map[dep.name] = dep
            # all_read_occurrences.extend(snode.read_writes.reads)

            # 수직적 절약 계산 (Vertical Savings)
            read_names = {dep.name for dep in all_reads_in_group}
            write_names = {dep.name for dep in all_writes_in_group}
            # 그룹 내부에서 생산되고 소비되는 중간 버퍼들 이름을 통해 비교
            common_buffer_names = read_names & write_names
          
            
            for name in common_buffer_names:
                if name in write_dep_map:
                    dep_to_use = write_dep_map[name]
                    vertical_score += self.dep_size_hint(dep_to_use)
            
            
            external_input_buffers = read_names - write_names

            buffer_readers = {name: set() for name in external_input_buffers}
            
            
            for snode in node_group.snodes:
                for read_dep in snode.read_writes.reads:
                    if read_dep.name in external_input_buffers:
                        buffer_readers[read_dep.name].add(snode)
                        
                        
            #수평적 절약 계산 (Horizontal Savings)
            # 중복 체크해서 중복된 절약이 계산 되지 않도록(일단 한번만 절약 하는 걸로)
            for name, readers in buffer_readers.items():
                num_reading_nodes = len(readers)
                if name not in counted_horizontal_buffers and num_reading_nodes > 1:
                    if name in all_buffer_deps_map:
                        dep_obj_for_size = all_buffer_deps_map[name]
                        horizontal_score += self.dep_size_hint(dep_obj_for_size)
                        counted_horizontal_buffers.add(name)
            
        
                
        # 최종 점수 = 수직적 절약 + 수평적 절약
        total_score = vertical_score + horizontal_score
        
        return total_score
    
    ## 감소량이 왜 적은지 알기위해서
    def calculate_traffic_breakdown(self, nodes):
        """
        전체 메모리 트래픽을 '고정 비용(Weights/IO)'과 '가변 비용(Inter-group)'으로 분리하여 계산합니다.
        """
        model_outputs = set(V.graph.get_output_names())
        
        fixed_traffic = 0    # 융합으로 줄일 수 없는 트래픽 (Weights, Inputs, Graph Outputs)
        variable_traffic = 0 # 융합으로 줄일 수 있는 트래픽 (Intermediate Buffers)
        
        buffer_writer_map = {} 
        all_buffer_deps_map = {} 

        # --- 1단계: 작성자(Writer) 매핑 ---
        for group in nodes:
            nodes_to_scan = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            for snode in nodes_to_scan:
                for write_dep in snode.read_writes.writes:
                    if isinstance(write_dep, MemoryDep) and write_dep.name:
                        buffer_writer_map[write_dep.name] = group
                        all_buffer_deps_map[write_dep.name] = write_dep
                
                # (Size Hint용 읽기 의존성도 저장)
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        if read_dep.name not in all_buffer_deps_map:
                            all_buffer_deps_map[read_dep.name] = read_dep

        # --- 2단계: 중간 버퍼 소비 여부 확인 (Inter-group Dependency) ---
        inter_group_reads = set()
        for group in nodes:
            nodes_to_scan = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            for snode in nodes_to_scan:
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        writer_group = buffer_writer_map.get(read_dep.name)
                        # 작성자가 있고, 작성자가 '나(현재 그룹)'와 다르다면 -> DRAM을 경유해야 함
                        if writer_group and writer_group != group:
                            inter_group_reads.add(read_dep.name)

        # --- 3단계: 트래픽 분류 및 계산 ---
        for group in nodes:
            nodes_to_process = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            
            # 중복 계산 방지용 (한 그룹 내에서 같은 버퍼를 여러 번 읽어도 1번만 카운트)
            buffers_read_in_this_group = set()
            buffers_written_in_this_group = set()

            for snode in nodes_to_process:
                # [READ Traffic]
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        buf_name = read_dep.name
                        if buf_name not in buffers_read_in_this_group:
                            writer_group = buffer_writer_map.get(buf_name)
                            
                            try:
                                size = self.dep_size_hint(all_buffer_deps_map[buf_name])
                            except:
                                continue

                            if writer_group is None:
                                # Case 1: 작성자가 없음 -> 모델 외부 입력(Inputs) 또는 가중치(Weights)
                                # ==> [고정 비용] (융합해도 사라지지 않음)
                                fixed_traffic += size
                            elif writer_group != group:
                                # Case 2: 다른 그룹이 씀 -> 중간 버퍼(Intermediate) 읽기
                                # ==> [가변 비용] (더 융합하면 사라질 수 있음)
                                variable_traffic += size
                            # Case 3: 같은 그룹이 씀 -> Shared Mem/Reg -> Traffic 0
                            
                            buffers_read_in_this_group.add(buf_name)

                # [WRITE Traffic]
                for write_dep in snode.read_writes.writes:
                    if isinstance(write_dep, MemoryDep) and write_dep.name:
                        buf_name = write_dep.name
                        if buf_name not in buffers_written_in_this_group:
                            try:
                                size = self.dep_size_hint(all_buffer_deps_map[buf_name])
                            except:
                                continue

                            is_output = buf_name in model_outputs
                            is_intermediate = buf_name in inter_group_reads

                            if is_output:
                                # Case 1: 모델의 최종 출력 -> 무조건 DRAM에 써야 함
                                # ==> [고정 비용]
                                fixed_traffic += size
                            elif is_intermediate:
                                # Case 2: 다른 그룹이 읽음 -> 중간 버퍼(Intermediate) 쓰기
                                # ==> [가변 비용]
                                variable_traffic += size
                            # Case 3: 아무도 안 읽음(Dead)거나 내부 소비 -> Traffic 0

                            buffers_written_in_this_group.add(buf_name)

        total_traffic = fixed_traffic + variable_traffic
        
        # --- 증명용 로그 출력 ---
        # print(f"Total DRAM Traffic: {total_traffic / 1e9:.2f} GB")
        # print(f"  - Fixed (Weights/IO): {fixed_traffic / 1e9:.2f} GB ({fixed_traffic/total_traffic*100:.1f}%)")
        # print(f"  - Variable (Intermediate): {variable_traffic / 1e9:.2f} GB ({variable_traffic/total_traffic*100:.1f}%)")
        
        print(f"Total DRAM Traffic: {total_traffic} BYTE")
        print(f"  - Fixed (Weights/IO): {fixed_traffic} BYTE ({fixed_traffic/total_traffic*100:.1f}%)")
        print(f"  - Variable (Intermediate): {variable_traffic} BYTE ({variable_traffic/total_traffic*100:.1f}%)")
        
        
        return total_traffic
    
    
    def calculate_traffic_breakdown_strict_fixed(self, nodes):
        model_outputs = set(V.graph.get_output_names())
        
        # 1. Fixed Traffic은 'Unique'한 텐서의 크기로 고정 (Set 사용)
        fixed_tensors = set()
        
        # 2. Variable Traffic은 기존처럼 '이동 횟수'로 계산
        variable_traffic = 0
        
        buffer_writer_map = {} 
        all_buffer_deps_map = {} 
        inter_group_reads = set()
        
        for group in nodes:
            nodes_to_scan = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            for snode in nodes_to_scan:
                for write_dep in snode.read_writes.writes:
                    if isinstance(write_dep, MemoryDep) and write_dep.name:
                        buffer_writer_map[write_dep.name] = group
                        all_buffer_deps_map[write_dep.name] = write_dep
                
                # (Size Hint용 읽기 의존성도 저장)
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        if read_dep.name not in all_buffer_deps_map:
                            all_buffer_deps_map[read_dep.name] = read_dep

        # --- 2단계: 중간 버퍼 소비 여부 확인 (Inter-group Dependency) ---
        inter_group_reads = set()
        for group in nodes:
            nodes_to_scan = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            for snode in nodes_to_scan:
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        writer_group = buffer_writer_map.get(read_dep.name)
                        # 작성자가 있고, 작성자가 '나(현재 그룹)'와 다르다면 -> DRAM을 경유해야 함
                        if writer_group and writer_group != group:
                            inter_group_reads.add(read_dep.name)


        # --- 트래픽 계산 ---
        for group in nodes:
            nodes_to_process = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            buffers_read_in_this_group = set()
            buffers_written_in_this_group = set()

            for snode in nodes_to_process:
                # [READ]
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        buf_name = read_dep.name
                        if buf_name not in buffers_read_in_this_group:
                            writer_group = buffer_writer_map.get(buf_name)
                            try:
                                size = self.dep_size_hint(all_buffer_deps_map[buf_name])
                            except: continue

                            if writer_group is None:
                                # [FIXED] 모델 입력/가중치 -> Set에 추가 (중복 제거됨)
                                fixed_tensors.add(buf_name)
                            elif writer_group != group:
                                # [VARIABLE] 중간 버퍼 읽기 -> 계속 더함 (트래픽)
                                variable_traffic += size
                            
                            buffers_read_in_this_group.add(buf_name)

                # [WRITE]
                for write_dep in snode.read_writes.writes:
                    if isinstance(write_dep, MemoryDep) and write_dep.name:
                        buf_name = write_dep.name
                        if buf_name not in buffers_written_in_this_group:
                            try:
                                size = self.dep_size_hint(all_buffer_deps_map[buf_name])
                            except: continue

                            if buf_name in model_outputs:
                                # [FIXED] 모델 출력 -> Set에 추가
                                fixed_tensors.add(buf_name)
                            elif buf_name in inter_group_reads:
                                # [VARIABLE] 중간 버퍼 쓰기 -> 계속 더함
                                variable_traffic += size
                            
                            buffers_written_in_this_group.add(buf_name)

        # Fixed는 마지막에 한 번만 계산
        fixed_traffic = 0
        for buf_name in fixed_tensors:
            if buf_name in all_buffer_deps_map:
                fixed_traffic += self.dep_size_hint(all_buffer_deps_map[buf_name])

        total_traffic = fixed_traffic + variable_traffic
        
        print(f"Total: {total_traffic} (Fixed: {fixed_traffic}, Var: {variable_traffic})")
        return total_traffic
    
    
    
    
    # 전체 그래프의 읽고/쓰는 buffer size 총 합
    def calculate_traffic_after_fusion(self, nodes):
        model_outputs = V.graph.get_output_names()
        
        total_dram_traffic = 0
        buffer_writer_map = {} # 버퍼 작성자 추적
        all_buffer_deps_map = {} # 대표 MemoryDep 저장 (SizeHint 계산용)
        

        # --- 1단계: 작성자 맵 & 대표 의존성 맵 생성 ---
        for group in nodes:
            nodes_to_scan = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            for snode in nodes_to_scan:
                # 쓰기 정보 저장 (작성자 맵)
                for write_dep in snode.read_writes.writes:
                    if isinstance(write_dep, MemoryDep) and write_dep.name:
                        buffer_writer_map[write_dep.name] = group
                        # 대표 객체 맵 업데이트 (쓰기 객체 우선)
                        all_buffer_deps_map[write_dep.name] = write_dep

                # 읽기 정보도 대표 객체 맵에 추가 (쓰기 객체가 없었을 경우)
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        # 쓰기 객체가 이미 있다면 덮어쓰지 않음
                        if read_dep.name not in all_buffer_deps_map:
                            all_buffer_deps_map[read_dep.name] = read_dep
        
                               
        # --- (추가) 어떤 버퍼가 다른 그룹에 의해 읽히는지 미리 계산 ---
        #     (읽는 그룹이 여러 개일 수 있으므로 Set 사용)
        inter_group_reads = {}
        for group in nodes:
            nodes_to_scan = group.snodes if isinstance(group, FusedSchedulerNode) else [group]
            for snode in nodes_to_scan:
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        # write buffer가 어떤 group에 속해있는지 확인(read buffer로 사용된 write buffer가 있을 때만)
                        writer_group = buffer_writer_map.get(read_dep.name)
                        # 작성자가 있고, 현재 그룹과 다르다면 inter_group_reads에 기록
                        if writer_group and writer_group != group:
                            if read_dep.name not in inter_group_reads:
                                inter_group_reads[read_dep.name] = set()
                            inter_group_reads[read_dep.name].add(group)
        
        # 각 node가 GPU 메모리에서 읽기/쓰기 버퍼
        # --- 2단계: 각 그룹별 트래픽 계산 ---
        for group in nodes:
            group_read_traffic = 0
            group_write_traffic = 0
            buffers_read_in_this_group = set() # 그룹 내 고유 읽기 추적용
            buffers_written_in_this_group = set() # 그룹 내 고유 쓰기 추적용 (중복 방지)

            nodes_to_process = group.snodes if isinstance(group, FusedSchedulerNode) else [group]

            for snode in nodes_to_process:
                # --- 읽기(Read) 트래픽 계산 ---
                for read_dep in snode.read_writes.reads:
                    if isinstance(read_dep, MemoryDep) and read_dep.name:
                        buf_name = read_dep.name
                        # 이 그룹에서 이 버퍼를 처음 읽는지 확인
                        if buf_name not in buffers_read_in_this_group:
                            writer_group = buffer_writer_map.get(buf_name)
                            # 외부 입력이거나 다른 그룹에서 생성된 경우 DRAM Read 발생
                            is_external_input = (writer_group is None) # 작성자 없음 = 외부 입력
                            is_inter_group_read = (writer_group is not None and writer_group != group)

                            if is_external_input or is_inter_group_read:
                                if buf_name in all_buffer_deps_map:
                                    try:
                                        size = self.dep_size_hint(all_buffer_deps_map[buf_name])
                                        group_read_traffic += size
                                        buffers_read_in_this_group.add(buf_name) # 읽음 처리
                                    except Exception as e:
                                        print(f"  [Read] Buffer: {buf_name} - Error getting size: {e}")
                                
                            # else: 그룹 내부에서 생성된 버퍼 읽기 (DRAM Read X)

                # --- 쓰기(Write) 트래픽 계산 ---
                for write_dep in snode.read_writes.writes:
                    if isinstance(write_dep, MemoryDep) and write_dep.name:
                        buf_name = write_dep.name
                        # 이 그룹에서 이 버퍼를 DRAM에 처음 쓰는 것인지 확인 
                        if buf_name not in buffers_written_in_this_group:
                            # 이 쓰기가 DRAM으로 나가야 하는지 확인
                            is_read_by_other_group = buf_name in inter_group_reads
                            is_model_output = buf_name in model_outputs

                            if is_read_by_other_group or is_model_output:
                                if buf_name in all_buffer_deps_map:
                                    try:
                                        size = self.dep_size_hint(all_buffer_deps_map[buf_name])
                                        group_write_traffic += size
                                        buffers_written_in_this_group.add(buf_name) # 씀 처리
                                    except Exception as e:
                                        print(f"  [Write] Buffer: {buf_name} - Error getting size: {e}")
                                
                            # else: 그룹 내부에서만 사용되고 끝나면 DRAM Write 불필요
                            
            total_dram_traffic += group_read_traffic + group_write_traffic
        return total_dram_traffic
    
    def get_possible_fusions_with_highest_priority(
        self, possible_fusions: list[tuple[BaseSchedulerNode, BaseSchedulerNode]]
    ) -> list[tuple[BaseSchedulerNode, BaseSchedulerNode]]:
        # Group the possible fusions based on their priority from the backend.
        # Only return the group of possible fusions with highest priority.
        if len(possible_fusions) == 0:
            return possible_fusions
        possible_fusions_group_by_priority: dict[
            int, list[tuple[BaseSchedulerNode, BaseSchedulerNode]]
        ] = {}

        for node1, node2 in possible_fusions:
            assert node1.get_device() == node2.get_device()
            device = node1.get_device()
            fusion_pair_priority = int(
                self.get_backend(device).get_fusion_pair_priority(node1, node2)
            )
            if fusion_pair_priority not in possible_fusions_group_by_priority:
                possible_fusions_group_by_priority[fusion_pair_priority] = [
                    (node1, node2),
                ]
            else:
                possible_fusions_group_by_priority[fusion_pair_priority].append(
                    (node1, node2)
                )
        # return the possible fusions with highest priority
        possible_fusions_with_highest_priority = min(
            possible_fusions_group_by_priority.items(), key=operator.itemgetter(0)
        )[1]
        assert len(possible_fusions_with_highest_priority) > 0
        return possible_fusions_with_highest_priority
    
    
    # 기존에는 가장 높은 priorty만 했다면 나는 priorty대로 정렬한 결과를 모두 수행해본다.
    def get_all_possible_fusions_with_priority(
        self, possible_fusions: list[tuple[BaseSchedulerNode, BaseSchedulerNode]]
    ) -> list[tuple[BaseSchedulerNode, BaseSchedulerNode]]:
        # Group the possible fusions based on their priority from the backend.
        # Only return the group of possible fusions with highest priority.
        if len(possible_fusions) == 0:
            return []
        possible_fusions_group_by_priority: dict[
            int, list[tuple[BaseSchedulerNode, BaseSchedulerNode]]
        ] = {}

        for node1, node2 in possible_fusions:
            assert node1.get_device() == node2.get_device()
            device = node1.get_device()
            fusion_pair_priority = int(
                self.get_backend(device).get_fusion_pair_priority(node1, node2)
            )
            if fusion_pair_priority not in possible_fusions_group_by_priority:
                possible_fusions_group_by_priority[fusion_pair_priority] = [
                    (node1, node2),
                ]
            else:
                possible_fusions_group_by_priority[fusion_pair_priority].append(
                    (node1, node2)
                )
        # return the possible fusions with priority
        
        sorted_fusions = sorted(
                        possible_fusions, 
                        key = lambda pair : self.get_backend(pair[0].get_device()).get_fusion_pair_priority(pair[0], pair[1]),
        )
        
        # possible_fusions_with_highest_priority = min(
        #     possible_fusions_group_by_priority.items(), key=operator.itemgetter(0)
        # )[1]
        # assert len(possible_fusions_with_highest_priority) > 0
        return sorted_fusions
    
    
    

    def score_fusion_key(
        self, nodes: tuple[BaseSchedulerNode, BaseSchedulerNode]
    ) -> Any:
        """
        Shim for list.sort(key=...)
        """
        return V.choices.score_fusion(self, *nodes)

    def score_fusion_key2(
        self, nodes_with_buf_name: tuple[BaseSchedulerNode, BaseSchedulerNode]
    ) -> Any:
        """
        Shim for list.sort(key=...)
        """
        node1, node2, buf_name = nodes_with_buf_name
        
        return V.choices.score_fusion2(self, node1, node2)
    
    
    def compute_last_usage(self) -> None:
        """
        Populate node.last_usage recursively (also for the nodes within a FusedSchedulerNode)
        """

        future_used_buffers = OrderedSet(V.graph.get_output_names())

        for node in reversed(self.nodes):
            node.set_last_usage(future_used_buffers, self.mutation_real_name)
            future_used_buffers.update(node.last_usage)

    def free_buffers(self) -> None:
        """Free any buffers that are no longer needed"""
        for name in sorted(
            self.buffer_names_to_free
            - V.graph.removed_buffers
            - V.graph.wrapper_code.freed  # type: ignore[has-type]
        ):
            if name in self.name_to_buf:
                buf = self.name_to_buf[name]
                if buf.can_free():
                    V.graph.wrapper_code.codegen_free(buf.node)
            elif name in V.graph.graph_inputs:
                inp = V.graph.graph_inputs[name]
                if isinstance(inp, ir.TorchBindObject):
                    V.graph.wrapper_code.codegen_free(inp)
                elif isinstance(inp, ir.GeneratorState):
                    continue
                else:
                    storage = inp.data
                    assert (
                        isinstance(storage, ir.StorageBox) and storage.is_input_buffer()
                    )
                    V.graph.wrapper_code.codegen_free(storage.data)

        self.buffer_names_to_free.clear()

    def flush(self) -> None:
        for backend in self.backends.values():
            backend.flush()
        self.free_buffers()

    def codegen_extern_call(self, scheduler_node: ExternKernelSchedulerNode) -> None:
        assert isinstance(scheduler_node, ExternKernelSchedulerNode)
        # 'decide_inplace_update' stores the inplace update decisions in
        # the current kernel from where 'allocate' retrieve those decisions.
        # We have to make sure there is a non-NULL kernel handler to store
        # those inplace update decisions.
        counters["inductor"]["extern_calls"] += 1
        with V.set_kernel_handler(Kernel(increase_kernel_count=False)):
            scheduler_node.decide_inplace_update()
            scheduler_node.mark_run()
        node = scheduler_node.node
        assert isinstance(node, ir.ExternKernel), f"{type(node)=}"
        node.codegen(V.graph.wrapper_code)
        self.free_buffers()

    def create_backend(self, device: torch.device) -> BaseScheduling:
        assert not is_gpu(device.type) or device.index is not None, (
            f"{device} should have been normalized in lowering"
        )
        V.graph.add_device_info(device)

        device_scheduling = get_scheduling_for_device(device.type)
        if device_scheduling is None:
            raise RuntimeError(f"Unsupported device type: {device.type}")

        if not has_triton():
            if (
                device.type == "cuda"
                and (device_props := torch.cuda.get_device_properties(device)).major < 7
            ):
                raise GPUTooOldForTriton(device_props, inspect.currentframe())
            elif is_gpu(device.type) and not device.type == "mps":
                raise TritonMissing(inspect.currentframe())

        return device_scheduling(self)

    def get_backend(self, device: Optional[torch.device]) -> BaseScheduling:
        assert device is not None
        if device not in self.backends:
            self.backends[device] = self.create_backend(device)
        return self.backends[device]

    def enter_context(self, node: BaseSchedulerNode) -> None:
        def get_order(n: torch.fx.Node) -> int:
            if n not in self.origin_to_index:
                self.origin_to_index.update({n: i for i, n in enumerate(n.graph.nodes)})
            return self.origin_to_index[n]

        # Use a dict to have ordering
        origins = {
            (get_order(e), e): None
            for n in node.get_nodes()
            if n.node is not None
            for e in n.node.get_origins()
        }
        origins = list(origins.keys())
        if origins:
            _, last = max(origins, key=operator.itemgetter(0))
            V.graph.wrapper_code.enter_context(last)

    def can_buffer_be_removed_through_fusion(
        self, name: str, fused_node_names: OrderedSet[str]
    ) -> bool:
        try:
            users = self.name_to_buf[name].users
        except KeyError:
            return False
        return (
            all(user.is_weak or user.get_name() in fused_node_names for user in users)
            and name not in self.mutation_renames
            and name not in self.mutation_real_name
        )

    def should_partition(self, node: BaseSchedulerNode) -> bool:
        """Return True if we should partition the inductor graph on this node"""
        if isinstance(node, FusedSchedulerNode):
            return any(self.should_partition(snode) for snode in node.snodes)

        if not node.is_gpu():
            return True

        if node.node is None:
            return True

        if isinstance(node.node, ir.DeviceCopy):
            return True

        if isinstance(node.node, ir.Conditional):
            return True

        if getattr(node.node, "unbacked_bindings", None):
            return True

        if is_cudagraph_unsafe_op(node.node):
            return True

        return False

    def get_name_to_nodes(
        self,
    ) -> dict[str, Union[ir.IRNode, ir.TorchBindObject, sympy.Expr]]:
        """
        Return a mapping from name strings to the corresponding graph inputs or
        base scheduler node outputs.
        """
        name_to_node: dict[str, Union[ir.IRNode, ir.TorchBindObject, sympy.Expr]] = {}
        name_to_node.update(V.graph.graph_inputs)

        for node in self.nodes:
            for name, scheduler_buffer in node.outputs_by_name.items():
                name_to_node[name] = scheduler_buffer.node

        return name_to_node

    def compute_graph_partition_maps(
        self,
        signatures: list[GraphPartitionSignature],
    ) -> None:
        """
        computes a mapping from partition input/output indices to graph input/output
        indices for each partition.
        """
        name_to_graph_input_index = {
            name: idx for idx, name in enumerate(V.graph.graph_inputs)
        }
        name_to_graph_output_index = {
            name: idx for idx, name in enumerate(V.graph.get_output_names())
        }

        V.graph.partition_maps = []
        for partition_id, signature in enumerate(signatures):
            if signature.skip_cudagraph:
                # Note: [Graph Partition Map for CUDAGraph]
                # number of partition map should be the same as the number of generated
                # partition functions. This assumption will be used when cudagraphify
                # each partition function.
                continue

            input_mapping = []
            for name in signature.input_nodes:
                input_mapping.append(name_to_graph_input_index.get(name))

            output_mapping = []
            for node in signature.output_nodes:
                output_mapping.append(name_to_graph_output_index.get(node.get_name()))

            V.graph.partition_maps.append(
                GraphPartitionMap(
                    partition_id,
                    input_mapping,
                    output_mapping,
                    signature.constant_names,
                )
            )

    def get_graph_partition_symbol_inputs(
        self,
        partition: PartitionType,
        input_nodes: dict[str, Union[ir.IRNode, ir.TorchBindObject, sympy.Expr]],
    ) -> OrderedSet[sympy.Symbol]:
        """
        Returns all symbol inputs which are required to be in scope to successfully
        perform codegen for this graph partition, including:
        - free symbols used in partition nodes
        - free symbols in partition input/node shapes, strides, and offsets. This is needed
          for recording cudagraphs for tensors with dynamic shapes.
        """

        def get_layout_symints(node: ir.IRNode) -> OrderedSet[sympy.Symbol]:
            free_symbol_uses: OrderedSet[sympy.Symbol] = OrderedSet()
            layout = node.maybe_get_layout()
            if isinstance(layout, ir.Layout):
                free_symbol_uses.update(
                    free_symbols(layout.size)
                    | free_symbols(layout.stride)
                    | free_symbols(layout.offset)
                )
                if isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
                    # symint may be used as index in layout.target
                    free_symbol_uses.update(get_layout_symints(layout.target))
            else:
                assert layout is None, (
                    f"Expect layout to be None but found layout={layout}"
                )
            return free_symbol_uses

        def get_scheduler_node_symbol_uses(
            node: BaseSchedulerNode,
        ) -> OrderedSet[sympy.Symbol]:
            """
            Gets symbols used in node.
            """
            if isinstance(node, FusedSchedulerNode):
                return OrderedSet().union(
                    *(get_scheduler_node_symbol_uses(snode) for snode in node.snodes)
                )
            assert node.node is not None
            free_symbol_uses = node.node.get_free_symbol_uses()
            free_symbol_uses.update(
                *(get_layout_symints(ir_node) for ir_node in node.node.get_outputs())
            )
            return free_symbol_uses

        def get_input_node_symbols(
            node: Union[ir.IRNode, sympy.Expr, ir.TorchBindObject],
        ) -> OrderedSet[sympy.Symbol]:
            """
            Gets symbols used in input node shapes, strides, and offsets.
            """
            if isinstance(node, ir.TorchBindObject):
                # TorchBindObject does not involve dynamic shapes yet
                return OrderedSet()
            elif isinstance(node, ir.IRNode):
                return get_layout_symints(node)
            else:
                # node cannot be sympy.Expr since node comes from read_writes and
                # read_writes does not contain sympy.Expr
                raise NotImplementedError(f"Unsupported input node type: {type(node)}")

        def filter_symbols(
            symbols: OrderedSet[sympy.Symbol],
        ) -> OrderedSet[sympy.Symbol]:
            """
            Filters a set of symbols that are required for codegen. Skip symbols
            that are always internal to kernels, such as SymT.TMP, SymT.INDEX,
            and SymT.R0_INDEX.
            """
            return OrderedSet(
                s
                for s in symbols
                if symbol_is_type(
                    s,
                    (
                        SymT.SIZE,
                        SymT.FLOAT,
                        SymT.UNBACKED_INT,
                        SymT.UNBACKED_FLOAT,
                    ),
                )
            )

        candidate_symbols: OrderedSet[sympy.Symbol] = OrderedSet().union(
            *(get_scheduler_node_symbol_uses(node) for node in partition)
        )
        candidate_symbols.union(
            *(get_input_node_symbols(node) for _, node in input_nodes.items())
        )

        candidate_symbols = filter_symbols(candidate_symbols)

        res: OrderedSet[sympy.Symbol] = OrderedSet()
        for s in candidate_symbols:
            symplified_s = V.graph.sizevars.simplify(s)
            # use free_symbols only when s is simplified to an Integer or expr
            res.update(symplified_s.free_symbols)

        return OrderedSet(sorted(res, key=operator.attrgetter("name")))

    def get_graph_partition_signature(
        self, partitions: list[PartitionType], skip_cudagraphs: list[bool]
    ) -> list[GraphPartitionSignature]:
        """
        Gets signature for each graph partition, including input nodes, output nodes, and
        whether deallocating an input within graph partition.
        """
        signatures = []

        unmet_output_names = OrderedSet(V.graph.get_output_names())
        name_to_node = self.get_name_to_nodes()

        def is_none_layout(buf_name: str) -> bool:
            """
            Checks if buf_name is NoneLayout. Buffers with NoneLayout is not allocated
            so graph partition should not take it as inputs or outputs.
            """
            buf = self.name_to_buf.get(buf_name, None)

            if buf is None:
                return False

            if isinstance(buf.node.layout, NoneLayout):
                if isinstance(buf.node, ir.MutationOutput) and (
                    real_name := self.mutation_real_name.get(buf_name, None)
                ):
                    return is_none_layout(real_name)

                return True

            return False

        for partition, skip_cudagraph in zip(
            reversed(partitions), reversed(skip_cudagraphs)
        ):
            output_names: OrderedSet[str] = OrderedSet()

            for node in partition:
                output_names.update(node.outputs_by_name.keys())

            returned_output_names = output_names.intersection(unmet_output_names)

            # all reads/writes are partition inputs except those generated
            # within the partition and tensor constants
            read_writes = dependencies.ReadWrites.merge_list(
                [node.read_writes for node in partition]
            )

            # WeakDep is fake dependency on unused buffer. It should not appear
            # in partition_input_names for inputs that are actually read or written.
            partition_input_names = (
                OrderedSet(
                    [
                        x.name
                        for x in read_writes.reads | read_writes.writes
                        if not is_none_layout(x.name)
                    ]
                )
                - output_names
            )

            partition_input_names = OrderedSet(
                self.mutation_real_name.get(name, name)
                for name in partition_input_names
            )

            buffer_names_to_free: OrderedSet[str] = OrderedSet()
            for node in partition:
                buffer_names_to_free.update(node.last_usage)

            input_nodes = {
                name: name_to_node[name]
                for name in partition_input_names
                if name in name_to_node
            }
            input_deallocation = {
                name: True if name in buffer_names_to_free else False
                for name in partition_input_names
                if name in name_to_node
            }

            # if an input tensor is not freed in the partition function, it should
            # also be returned as an output. This brings benefits to cudagraph
            # since the returned output tensor is a cudagraph managed tensor with
            # a static tensor address.
            extra_output_names = [
                name
                for name in partition_input_names
                if name in name_to_node and name not in buffer_names_to_free
            ]

            returned_output_names.update(extra_output_names)

            returned_output_names = OrderedSet(
                self.mutation_real_name.get(name, name)
                for name in returned_output_names
            )

            output_nodes = [
                name_to_node[name]
                for name in returned_output_names
                if not is_none_layout(name)
            ]

            constant_names = [
                name for name in partition_input_names if name in V.graph.constants
            ]

            symbol_inputs = self.get_graph_partition_symbol_inputs(
                partition, input_nodes
            )

            partition_signature = GraphPartitionSignature(
                symbol_inputs,
                input_nodes,
                output_nodes,
                input_deallocation,
                skip_cudagraph,
                constant_names,
            )

            signatures.append(partition_signature)

            unmet_output_names = partition_input_names.union(
                unmet_output_names - returned_output_names
            )

        return signatures[::-1]

    def clean_removed_buffer_from_partition_signatures(
        self, signature: GraphPartitionSignature
    ) -> GraphPartitionSignature:
        """
        Updates the partition signature by removing buffers specified in
        V.graph.removed_buffers. See [Note: Removed Graph Partition Arguments]
        """
        input_nodes = {
            name: buffer
            for name, buffer in signature.input_nodes.items()
            if name not in V.graph.removed_buffers
        }
        input_deallocation = {
            name: val
            for name, val in signature.input_deallocation.items()
            if name not in V.graph.removed_buffers
        }
        output_nodes = [
            node
            for node in signature.output_nodes
            if node.maybe_get_name() not in V.graph.removed_buffers
        ]
        constant_names = [
            name
            for name in signature.constant_names
            if name not in V.graph.removed_buffers
        ]
        return GraphPartitionSignature(
            signature.symbol_inputs,
            input_nodes,
            output_nodes,
            input_deallocation,
            signature.skip_cudagraph,
            constant_names,
        )

    def reorder_for_minimizing_partition(
        self,
        nodes: list[BaseSchedulerNode],
    ) -> list[BaseSchedulerNode]:
        """
        Reorder nodes to minimize the number of partitions via a bfs
        topological sort. This is the optimal reordering such that the
        number of partitions cannot be reduced further. This may be
        sub-optimal for other metrics such as peak memory. This does not
        change relative orders of two cudagraphable nodes, nor the
        relative order of two non_cudagraphable nodes.
        """
        import heapq

        node_to_indegree: dict[BaseSchedulerNode, int] = dict()
        cudagraphable_nodes: list[tuple[int, BaseSchedulerNode]] = []
        non_cudagraphable_nodes: list[tuple[int, BaseSchedulerNode]] = []
        node_to_index = {node: idx for idx, node in enumerate(nodes)}

        def insert_pending_nodes(node: BaseSchedulerNode) -> None:
            node_with_index = (node_to_index[node], node)
            if self.should_partition(node):
                heapq.heappush(non_cudagraphable_nodes, node_with_index)
            else:
                heapq.heappush(cudagraphable_nodes, node_with_index)

        def update_indegree(node: BaseSchedulerNode) -> None:
            for succ_node in node.mpi_node.succ_nodes:
                assert node_to_indegree[succ_node] > 0
                node_to_indegree[succ_node] -= 1
                if node_to_indegree[succ_node] == 0:
                    insert_pending_nodes(succ_node)

        for node in nodes:
            node_to_indegree[node] = len(node.mpi_node.pred_nodes)
            if node_to_indegree[node] == 0:
                insert_pending_nodes(node)

        schedule: list[BaseSchedulerNode] = []
        num_iters: int = 0
        while num_iters < len(nodes) and (
            non_cudagraphable_nodes or cudagraphable_nodes
        ):
            while non_cudagraphable_nodes:
                _, node = heapq.heappop(non_cudagraphable_nodes)
                schedule.append(node)
                update_indegree(node)

            while cudagraphable_nodes:
                _, node = heapq.heappop(cudagraphable_nodes)
                schedule.append(node)
                update_indegree(node)

            num_iters += 1

        if num_iters > len(nodes):
            raise RuntimeError(
                """
                Failed to schedule, while loop ran too long when
                reordering for minimizing the num of partitions
                """
            )

        return schedule

    def maybe_reorder_for_minimizing_partition(
        self,
        nodes: list[BaseSchedulerNode],
    ) -> list[BaseSchedulerNode]:
        """
        Reorder nodes to minimize the number of partitions if this only slightly
        increase peak memory.
        """
        from .memory import estimate_peak_memory, prepare_planning_info

        graph_outputs = OrderedSet(V.graph.get_output_names())

        default_peak_memory, name_to_freeable_input_buf = prepare_planning_info(
            nodes,
            self.name_to_buf,
            self.name_to_fused_node,
            OrderedSet(V.graph.graph_inputs.keys()),
            graph_outputs,
        )

        reordered_nodes = self.reorder_for_minimizing_partition(nodes)
        reorder_peak_memory, _ = estimate_peak_memory(
            reordered_nodes, name_to_freeable_input_buf, graph_outputs
        )

        # 1.1 here means 10% extra peak memory budget which is quite arbitrary
        if reorder_peak_memory < default_peak_memory * 1.1:
            return reordered_nodes

        return nodes

    def reorder_for_partition_with_simple_dependency(
        self, nodes: list[BaseSchedulerNode]
    ) -> list[BaseSchedulerNode]:
        """
        Reorder a node if it should be partitioned and has simple dependency:
        1. move a partitioned node to the front if it has no dependency
        2. move a partitioned node to the back if it is only used by OutputNode
        3. otherwise do not reorder
        """

        front: list[BaseSchedulerNode] = []
        middle: list[BaseSchedulerNode] = []
        back: list[BaseSchedulerNode] = []

        def only_output_user(node: BaseSchedulerNode) -> bool:
            for buf in node.get_outputs():
                for use in buf.users:
                    if not isinstance(use.node, OutputNode):
                        return False
            return True

        for node in nodes:
            should_partition = self.should_partition(node)
            if should_partition and len(node.unmet_dependencies) == 0:
                front.append(node)
            elif should_partition and only_output_user(node):
                back.append(node)
            else:
                middle.append(node)

        return front + middle + back

    def graph_partition(
        self,
    ) -> tuple[list[PartitionType], list[GraphPartitionSignature]]:
        """
        Given a list of BaseSchedulerNodes, split into a list of
        graph partitions and compute partition input/output signatures.
        """
        partitions: list[PartitionType] = []
        skip_cudagraph = True
        cur_partition: PartitionType = []
        skip_cudagraphs = []
        for node in self.nodes:
            should_partition = self.should_partition(node)
            if cur_partition and skip_cudagraph != should_partition:
                partitions.append(cur_partition)
                skip_cudagraphs.append(skip_cudagraph)
                cur_partition = []

            skip_cudagraph = should_partition
            cur_partition.append(node)

        if cur_partition:
            partitions.append(cur_partition)
            skip_cudagraphs.append(skip_cudagraph)

        signatures = self.get_graph_partition_signature(
            partitions=partitions, skip_cudagraphs=skip_cudagraphs
        )
        self.compute_graph_partition_maps(signatures)

        return partitions, signatures

    def codegen(self) -> None:
        with dynamo_timed("Scheduler.codegen"):
            return (
                self._codegen_partitions()
                if torch._inductor.config.graph_partition
                else self._codegen(self.nodes)
            )

    def _codegen_partition_wrapper(
        self,
        partition: PartitionType,
        signature: GraphPartitionSignature,
    ) -> None:
        """Codegen a partition given its inputs/outputs"""
        from .codegen.wrapper import SubgraphPythonWrapperCodegen

        parent_wrapper_code = V.graph.wrapper_code
        graph_partition_id = next(self._graph_partition_counter)

        with V.graph.set_current_wrapper_code():
            V.graph.init_wrapper_code(
                is_subgraph=True,
                subgraph_name=f"partition_{graph_partition_id}",
                parent_wrapper_code=parent_wrapper_code,
                partition_signatures=signature,
            )
            self._codegen(partition)

            # Note: [Removed Graph Partition Arguments]
            # Graph partition relies on node.read_writes to analyze the partition
            # inputs and outputs. However, during codegen, we may decide some buffers
            # are internal to a kernel (e.g., triton kernel) such that these buffers
            # are never actually defined. This information is collected during codegen
            # and recorded in V.graph.removed_buffers. So we cleanup signature and write
            # prefix (i.e., generating call function and return outputs) after we have
            # codegen the partition.
            assert isinstance(V.graph.wrapper_code, SubgraphPythonWrapperCodegen)
            signature = self.clean_removed_buffer_from_partition_signatures(signature)
            V.graph.wrapper_code.partition_signatures = signature
            V.graph.wrapper_code.write_prefix()

            partition_code, _ = V.graph.wrapper_code.generate(V.graph.is_inference)

        V.graph.wrapper_code.define_subgraph_launcher_fn(partition_code.value)

        V.graph.wrapper_code.codegen_partition_call(graph_partition_id, signature)
        V.graph.wrapper_code.allocated.update(  # type: ignore[has-type]
            [node.get_name() for node in signature.output_nodes]
        )

    def _codegen_partitions(self) -> None:
        """
        Split nodes into partitions and codegen each partition into separate functions.
        This allows further applying different optimizations (e.g., cudagraph) to
        each function.
        """
        partitions, signatures = self.graph_partition()

        for partition, signature in zip(partitions, signatures):
            assert len(partition) >= 1, (
                f"Each partition must have at least one node but found {len(partition)}"
            )

            if signature.skip_cudagraph:
                self._codegen(partition)
            else:
                self._codegen_partition_wrapper(partition, signature)

        num_partitions = next(self._graph_partition_counter)
        V.graph.wrapper_code.set_all_partition_names(num_partitions)

        # See [Note: Graph Partition Map for CUDAGraph]
        if num_partitions > 0:
            assert V.graph.partition_maps is not None
            assert num_partitions == len(V.graph.partition_maps), (
                f"Expect {num_partitions} partition maps but got {len(V.graph.partition_maps)}"
            )

    def _codegen(self, nodes: list[BaseSchedulerNode]) -> None:
        if config.check_stack_no_cycles_TESTING_ONLY:
            import torch._dynamo.convert_frame

            stack = traceback.extract_stack()
            seen: OrderedSet[tuple[str, int | None]] = OrderedSet()
            for frame in reversed(stack):
                # This is where maybe_cprofile is
                if (
                    frame.name == "_compile_inner"
                    and frame.filename == torch._dynamo.convert_frame.__file__
                ):
                    break
                key = (frame.filename, frame.lineno)
                assert key not in seen, (
                    f"Duplicate stack frame {frame.filename}:{frame.lineno}; "
                    "did you add a decorator to one of the functions in this stack "
                    "trace?  If so, try using a context manager instead."
                )
                seen.add(key)

        self.current_device = None
        for node in nodes:
            if log.isEnabledFor(logging.DEBUG):
                try:
                    log.debug(
                        "Generating code for node %s with estimated runtime %f",
                        node.get_name(),
                        node.get_estimated_runtime(),
                    )
                except Exception:
                    log.debug(
                        "Generating code for node %s with estimated runtime 0.0",
                        node.get_name(),
                    )

            self.enter_context(node)

            if device := node.get_device():
                if (
                    device != self.current_device
                    or node.is_extern()
                    or node.is_template()
                ):
                    self.flush()
                if device != self.current_device:
                    if self.current_device and device_need_guard(
                        self.current_device.type
                    ):
                        V.graph.wrapper_code.codegen_device_guard_exit()
                    self.current_device = device
                    if device_need_guard(device.type):
                        assert device.index is not None, "device should have an index"
                        V.graph.wrapper_code.codegen_device_guard_enter(device.index)

            self.buffer_names_to_free.update(node.last_usage)

            if node.is_template():
                prologue, template_node, epilogue = node.get_prologue_template_epilogue(
                    list(node.get_nodes())
                )
                self.get_backend(device).codegen_template(
                    template_node, epilogue, prologue
                )
            elif node.is_extern():
                node = typing.cast(ExternKernelSchedulerNode, node)
                self.codegen_extern_call(node)
            elif node.is_foreach():
                node = typing.cast(ForeachKernelSchedulerNode, node)
                backend_ = self.get_backend(device)
                from .codegen.cuda_combined_scheduling import CUDACombinedScheduling
                from .codegen.simd import SIMDScheduling

                if isinstance(backend_, (SIMDScheduling, CUDACombinedScheduling)):
                    backend = backend_
                else:
                    raise AssertionError(f"{type(self)=}")
                backend.codegen_combo_kernel(node)
            elif isinstance(node, (FusedSchedulerNode, SchedulerNode)):
                self.get_backend(device).codegen_node(node)
            else:
                assert isinstance(node, NopKernelSchedulerNode)
                node.mark_run()

            if config.triton.debug_sync_kernel:
                self.get_backend(device).codegen_sync()

            self.available_buffer_names.update(node.get_buffer_names())
            self.completed_operations.update(node.get_operation_names())

            if not isinstance(node, NopKernelSchedulerNode):
                device = node.get_device()
                if (
                    device is not None
                    and device.type != "meta"
                    and self.get_backend(device).ready_to_flush()
                ):
                    self.flush()

        if self.current_device and device_need_guard(self.current_device.type):
            # exit the outermost CUDA device guard. this is
            # important for nested indentation codegen-ing.
            V.graph.wrapper_code.codegen_device_guard_exit()

        self.flush()

    def benchmark_combo_kernel(
        self, node_list: Sequence[BaseSchedulerNode]
    ) -> tuple[float, float, list[Optional[str]]]:
        """
        Benchmark fused list of nodes and return the execution time
        in milliseconds on randomly generated inputs.
        """
        device = node_list[0].get_device()
        V.graph.scheduler = self
        self.current_device = device
        assert device is not None
        backend = self.get_backend(device)
        return backend.benchmark_combo_kernel(node_list)

    def speedup_by_combo_kernel(self, nodes: list[BaseSchedulerNode]) -> bool:
        """
        If config.benchmark_fusion is False, always return True.
        Otherwise, return True if fusion can brings speedup.
        """
        if not config.benchmark_combo_kernel:
            return True

        subkernel_nodes = nodes
        device = subkernel_nodes[0].get_device()

        # don't support benchmark fusion for CPU right now.
        if device is None or device.type == "cpu":
            return True

        from triton.compiler.errors import CompilationError

        ms1, path1_list = 0.0, []
        for i, snode in enumerate(subkernel_nodes):
            node_list = snode.get_nodes()
            # We can not accurately benchmark kernel using atomic_add
            # due to how we generate random integer inputs.
            if self._any_atomic_add(node_list):
                fusion_log.debug(
                    "ComboKernel: benchmarking may not accurate due to atomic_add"
                )

            try:
                ms, path = self.benchmark_fused_nodes(node_list)
                if math.isinf(ms):
                    fusion_log.debug(
                        "ComboKernel benchmark: register spilling of %d-th subkernel",
                        i,
                    )
                    return False
            except CompilationError as e:
                # workaround triton issue: https://github.com/triton-lang/triton/issues/2151
                if "Loop-carried variable" in str(e):
                    fusion_log.debug(
                        "ComboKernel benchmark: return True because of loop-carried variable"
                    )
                    return True  # allow fusion
                else:
                    raise
            ms1 += ms
            path1_list.append(path)

        try:
            ms2, ms2_clone, _path2_list = self.benchmark_combo_kernel(subkernel_nodes)
        except CompilationError as e:
            # workaround triton issue: https://github.com/triton-lang/triton/issues/2151
            if "Loop-carried variable" in str(e):
                fusion_log.debug(
                    "ComboKernel benchmark: return True because of loop-carried variable"
                )
                return True  # allow fusion
            else:
                raise

        # small kernels are very likely to have speedup but hard to benchmark. So we skip benchmarking.
        small_kernel = ms2 - ms2_clone < 0.3 or ms1 < 0.3
        if fusion_log.isEnabledFor(logging.DEBUG):
            if ms1 > ms2 or small_kernel:
                fusion_log.debug(
                    "can fuse (benchmark): fusing causes %sx speedup",
                    green_text(f"{ms1 / ms2:.3f}"),
                )
            else:
                fusion_log.debug(
                    "cannot fuse (benchmark): fusing causes %sx slowdown",
                    red_text(f"{ms1 / ms2:.3f}"),
                )
        # ms1 returned by benchmark_fused_nodes discounted clone time
        return ms2 - ms2_clone < ms1 or small_kernel

    def get_buffer_layout(self, buf_name: str) -> ir.Layout:
        buf = self.name_to_buf[buf_name]
        assert buf.node is not None
        return buf.node.get_layout()

    def update_zero_dim_cpu_tensor(self) -> None:
        for node in self.nodes:
            if node.is_gpu():
                for read in node.read_writes.reads:
                    buffer = V.graph.name_to_buffer.get(read.name)
                    if (
                        buffer
                        and get_device_type(buffer) == "cpu"
                        and not isinstance(
                            buffer.layout, (NoneLayout, MultiOutputLayout)
                        )
                        and buffer.get_size() == []
                    ):
                        V.graph.zero_dim_cpu_tensor_list.add(read.name)


class BaseScheduling:
    
    def __init__(self, scheduler: Optional[Scheduler]):
        super().__init__()
        self.scheduler = scheduler

    def free_buffers_in_scheduler(self) -> None:
        if self.scheduler:
            self.scheduler.free_buffers()

    def get_backend_features(self, device: torch.device) -> OrderedSet[BackendFeature]:
        """Return a set of .codegen.common.BackendFeature()"""
        return OrderedSet()

    def can_fuse_vertical(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """
        Check whether node1 and node2 can be vertically fused or not.
        """
        raise NotImplementedError

    def can_fuse_horizontal(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """
        Check whether node1 and node2 can be horizontally fused or not.
        """
        raise NotImplementedError

    def can_fuse_multi_outputs_template(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """
        A Multi-Output Template (referenced in #144012) is a template node
        with MultiOutputLayout, and its output buffers are instances of MultiOutput.
        In this context, we verify whether node1 represents the Multi-Output Template
        and node2 corresponds to one of its outputs. If so, we further check if
        backend supports this fusion.
        """
        return False

    def fuse(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> FusedSchedulerNode:
        """
        Fuse two nodes
        """
        if node1.is_foreach() or node2.is_foreach():
            return ForeachKernelSchedulerNode.fuse(node1, node2)
        else:
            return FusedSchedulerNode.fuse(node1, node2)

    def group_fn(
        self, sizes: Sequence[Sequence[sympy.Expr]]
    ) -> tuple[tuple[sympy.Expr, ...], ...]:
        """
        Process the iteration sizes in case a transformation needs to be applied.
        """
        raise NotImplementedError

    def codegen_template(
        self,
        template_node: BaseSchedulerNode,
        epilogue_nodes: Sequence[BaseSchedulerNode],
        prologue_nodes: Sequence[BaseSchedulerNode],
    ) -> Optional[str]:
        """
        Given a template node, generate a kernel.

        This function is only available for triton now. If the third-party backend behaves as a sub-class
        of TritonScheduling, it can override it or reuse it.
        """
        raise NotImplementedError

    def generate_kernel_code_from_nodes(
        self, nodes: Sequence[BaseSchedulerNode], benchmark_kernel: bool
    ) -> str:
        """
        Generate a kernel given a list of pre-fused nodes.
        """
        raise NotImplementedError

    def codegen_node(self, node: Union[FusedSchedulerNode, SchedulerNode]) -> None:
        """
        Generate a kernel given a list of pre-fused nodes.
        """
        raise NotImplementedError

    def codegen_sync(self) -> None:
        """
        Generate synchronization code for the kernel. This method depends on the hardware characteristics.
        """
        raise NotImplementedError

    def ready_to_flush(self) -> bool:
        """
        Check whether the backend is requesting the scheduler to flush the generated kernel.
        If not supported, please return False.
        """
        return False

    def flush(self) -> None:
        """
        Flush the generated kernel and python wrapper code to the source code file.
        """
        raise NotImplementedError

    def benchmark_fused_nodes(
        self, nodes: Sequence[BaseSchedulerNode]
    ) -> tuple[float, str]:
        """
        Benchmark fused list of nodes and return the execution time
        in milliseconds on randomly generated inputs.
        """
        raise NotImplementedError

    def benchmark_codegened_module(self, module: ModuleType) -> tuple[float, str]:
        """
        Benchmark a compiled module and return the execution time
        in milliseconds on randomly generated inputs.
        """
        raise NotImplementedError

    def get_fusion_pair_priority(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> int:
        """
        Return an unsigned integer which represents the priority of this fusion pair.
        The smaller is with higher priority.
        """
        return 0

    def benchmark_combo_kernel(
        self, node_list: Sequence[BaseSchedulerNode]
    ) -> tuple[float, float, list[Optional[str]]]:
        """
        Benchmark the list of nodes to combine and return the execution time
        and memory copy time in milliseconds on randomly generated inputs.
        """
        raise NotImplementedError
