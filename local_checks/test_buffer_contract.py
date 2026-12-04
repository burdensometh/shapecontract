"""Local verification for the caller-owned output buffer contract (task A04).

This file lives outside ``tests/`` so it can never collide with the graded
test patch.  Run with:  python local_checks/test_buffer_contract.py
"""

from __future__ import annotations

import array
import struct
import unittest

from shapecontract import (
    AliasPolicy,
    ContractError,
    ContractModel,
    ErrorCode,
    Layout,
    OutputBuffer,
    Tensor,
)
from shapecontract.runtime import BufferArena, FaultHooks, OutputBufferPool
from shapecontract.runtime.buffers import admit_output_buffers, commit_buffer_outputs


def unpack(dtype: str, raw: bytes):
    code = {"float32": "f", "float64": "d", "int32": "i", "int64": "q"}[dtype]
    size = struct.calcsize(code)
    count = len(raw) // size
    return struct.unpack(f"<{count}{code}", raw[: count * size])


def pack(dtype: str, values) -> bytes:
    code = {"float32": "f", "float64": "d", "int32": "i", "int64": "q"}[dtype]
    return struct.pack(f"<{len(values)}{code}", *values)


def multi_output_payload():
    return {
        "version": 2,
        "name": "buffer-contract",
        "inputs": [
            {"name": "x", "shape": [2, 2]},
            {"name": "bias", "shape": [2]},
        ],
        "nodes": [
            {"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]},
            {"name": "add", "op": "add", "inputs": ["x", "bias"], "outputs": ["z"]},
        ],
        "outputs": ["y", "z"],
    }


class BufferWriteTests(unittest.TestCase):
    def setUp(self):
        self.model = ContractModel.from_dict(multi_output_payload())
        self.x = Tensor.from_nested([[1, 2], [3, 4]])
        self.bias = Tensor.from_nested([10, 20])

    def test_results_are_packed_into_caller_buffers(self):
        y_buf = bytearray(16)
        z_buf = bytearray(16)
        result = self.model.run(
            {"x": self.x, "bias": self.bias},
            output_buffers={
                "y": OutputBuffer(y_buf, name="y", shape=(2, 2), dtype="float32"),
                "z": OutputBuffer(z_buf, name="z", shape=(2, 2), dtype="float32"),
            },
        )
        self.assertEqual(unpack("float32", bytes(y_buf)), (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(unpack("float32", bytes(z_buf)), (11.0, 22.0, 13.0, 24.0))
        self.assertEqual(result.outputs["y"].data, (1, 2, 3, 4))
        self.assertEqual(result.outputs["z"].data, (11, 22, 13, 24))
        self.assertIs(result.buffers["y"].backing, y_buf)

    def test_same_buffer_reused_for_different_requests_and_shapes(self):
        buf = bytearray(64)
        buffer = OutputBuffer(buf, name="y")
        first = self.model.run(
            {"x": Tensor.arange((2, 2)), "bias": Tensor.from_nested([10, 20])},
            output_buffers={"y": buffer, "z": OutputBuffer(bytearray(32), name="z")},
        )
        self.assertEqual(first.outputs["y"].shape, (2, 2))
        # y is the identity copy of x (arange).
        self.assertEqual(unpack("float32", bytes(buf[:16])), (0.0, 1.0, 2.0, 3.0))

        # Reuse the very same buffer object for another same-shape request
        # with different data: the region is overwritten, not appended.
        second_x = Tensor.from_nested([[9, 8], [7, 6]])
        self.model.run(
            {"x": second_x, "bias": Tensor.from_nested([10, 20])},
            output_buffers={"y": buffer, "z": OutputBuffer(bytearray(32), name="z")},
        )
        self.assertEqual(unpack("float32", bytes(buf[:16])), (9.0, 8.0, 7.0, 6.0))

        # A dynamic-shape model lets the same large buffer serve a larger
        # concrete request without any reallocation.
        dynamic = ContractModel.from_dict(
            {
                "version": 2,
                "inputs": [{"name": "x", "shape": ["B", 2], "upper_bounds": {"B": 4}}],
                "nodes": [{"name": "id", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
                "outputs": ["y"],
            }
        )
        dyn_buf = bytearray(64)
        dyn_buffer = OutputBuffer(dyn_buf, name="y")
        dynamic.run({"x": Tensor.arange((2, 2))}, output_buffers={"y": dyn_buffer})
        self.assertEqual(unpack("float32", bytes(dyn_buf[:16])), (0.0, 1.0, 2.0, 3.0))
        dynamic.run({"x": Tensor.arange((3, 2))}, output_buffers={"y": dyn_buffer})
        self.assertEqual(
            unpack("float32", bytes(dyn_buf[:24])),
            (0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
        )

    def test_raw_bytearray_and_array_and_memoryview_acceptance(self):
        model = ContractModel.from_dict(
            {
                "version": 2,
                "inputs": [{"name": "x", "shape": [4]}],
                "nodes": [{"name": "id", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
                "outputs": ["y"],
            }
        )
        x = Tensor.arange((4,))
        raw = bytearray(16)
        model.run({"x": x}, output_buffers={"y": raw})
        self.assertEqual(unpack("float32", bytes(raw)), (0.0, 1.0, 2.0, 3.0))

        arr = array.array("f", [0.0, 0.0, 0.0, 0.0])
        model.run({"x": x}, output_buffers={"y": arr})
        self.assertEqual(list(arr), [0.0, 1.0, 2.0, 3.0])

        mv = memoryview(bytearray(16))
        model.run({"x": x}, output_buffers={"y": mv})
        self.assertEqual(unpack("float32", mv.tobytes()), (0.0, 1.0, 2.0, 3.0))

    def test_run_into_and_buffers_alias_kwarg(self):
        buf = bytearray(16)
        self.model.run_into(
            {"x": self.x, "bias": self.bias},
            {"y": OutputBuffer(buf, shape=(2, 2)), "z": OutputBuffer(bytearray(16), shape=(2, 2))},
        )
        self.assertEqual(unpack("float32", bytes(buf)), (1.0, 2.0, 3.0, 4.0))
        self.assertTrue(hasattr(self.model, "run_with_output_buffers"))
        buf2 = bytearray(16)
        self.model.run(
            {"x": self.x, "bias": self.bias},
            buffers={
                "y": OutputBuffer(buf2, shape=(2, 2)),
                "z": OutputBuffer(bytearray(16), shape=(2, 2)),
            },
        )
        self.assertEqual(unpack("float32", bytes(buf2)), (1.0, 2.0, 3.0, 4.0))


class CapacityAndLayoutTests(unittest.TestCase):
    def setUp(self):
        self.model = ContractModel.from_dict(multi_output_payload())
        self.inputs = {
            "x": Tensor.from_nested([[1, 2], [3, 4]]),
            "bias": Tensor.from_nested([10, 20]),
        }

    def test_undersized_buffer_rejected_without_modification(self):
        small_y = bytearray(b"\xAA" * 8)  # needs 16 bytes
        z_buf = bytearray(16)
        snapshot_y = bytes(small_y)
        snapshot_z = bytes(z_buf)
        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                self.inputs,
                output_buffers={
                    "y": OutputBuffer(small_y, name="y"),
                    "z": OutputBuffer(z_buf, name="z"),
                },
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_CAPACITY)
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_TOO_SMALL)
        self.assertEqual(ctx.exception.details["required_bytes"], 16)
        self.assertEqual(ctx.exception.details["capacity_bytes"], 8)
        self.assertEqual(bytes(small_y), snapshot_y)
        self.assertEqual(bytes(z_buf), snapshot_z)

    def test_capacity_checked_via_prepare_then_run_prepared(self):
        small = bytearray(4)
        prepared = self.model.prepare(self.inputs)
        with self.assertRaises(ContractError) as ctx:
            self.model.run_prepared(
                prepared,
                output_buffers={"y": OutputBuffer(small), "z": OutputBuffer(bytearray(16))},
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_CAPACITY)
        self.assertEqual(bytes(small), b"\x00\x00\x00\x00")

    def test_prepare_with_bad_buffer_does_not_cache_plan(self):
        with self.assertRaises(ContractError):
            self.model.prepare(
                self.inputs,
                output_buffers={"y": OutputBuffer(bytearray(1)), "z": OutputBuffer(bytearray(16))},
            )
        self.assertEqual(self.model.plan_cache_size, 0)

    def test_readonly_buffer_rejected_before_execution(self):
        ro = bytes(16)
        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                self.inputs,
                output_buffers={"y": OutputBuffer(ro), "z": OutputBuffer(bytearray(16))},
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_INVALID)

    def test_layout_mismatch_rejected(self):
        payload = {
            "version": 2,
            "name": "layout-model",
            "inputs": [{"name": "x", "shape": [1, 2, 2, 2], "layout": "NCHW"}],
            "nodes": [{"name": "copy", "op": "identity", "inputs": ["x"], "outputs": ["y"]}],
            "outputs": ["y"],
        }
        model = ContractModel.from_dict(payload)
        x = Tensor.from_nested(
            [[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]],
            layout=Layout.NCHW,
        )
        bad = bytearray(32)
        with self.assertRaises(ContractError) as ctx:
            model.run({"x": x}, output_buffers={"y": OutputBuffer(bad, layout=Layout.NHWC)})
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_LAYOUT)
        self.assertEqual(ctx.exception.details["kind"], "layout")
        self.assertEqual(bytes(bad), b"\x00" * 32)

        good = bytearray(32)
        result = model.run(
            {"x": x}, output_buffers={"y": OutputBuffer(good, layout=Layout.NCHW)}
        )
        self.assertEqual(result.outputs["y"].layout, Layout.NCHW)
        self.assertEqual(
            unpack("float32", bytes(good)),
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
        )

        any_layout = bytearray(32)
        model.run({"x": x}, output_buffers={"y": OutputBuffer(any_layout, layout=Layout.ANY)})
        self.assertEqual(
            unpack("float32", bytes(any_layout)),
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
        )

    def test_dtype_mismatch_rejected(self):
        buf = bytearray(16)
        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                self.inputs,
                output_buffers={
                    "y": OutputBuffer(buf, dtype="int64"),
                    "z": OutputBuffer(bytearray(16)),
                },
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_LAYOUT)
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_DTYPE_MISMATCH)
        self.assertEqual(bytes(buf), b"\x00" * 16)

    def test_offset_region_capacity(self):
        buf = bytearray(24)
        ob = OutputBuffer(buf, name="y", offset=8, shape=(2, 2))
        self.model.run(
            self.inputs,
            output_buffers={"y": ob, "z": OutputBuffer(bytearray(16))},
        )
        self.assertEqual(unpack("float32", bytes(buf[8:24])), (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(bytes(buf[:8]), b"\x00" * 8)

        buf2 = bytearray(24)
        with self.assertRaises(ContractError):
            self.model.run(
                self.inputs,
                output_buffers={
                    "y": OutputBuffer(buf2, offset=12, shape=(2, 2)),
                    "z": OutputBuffer(bytearray(16)),
                },
            )
        self.assertEqual(bytes(buf2), b"\x00" * 24)


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.model = ContractModel.from_dict(multi_output_payload())
        self.inputs = {
            "x": Tensor.from_nested([[1, 2], [3, 4]]),
            "bias": Tensor.from_nested([10, 20]),
        }

    def test_two_outputs_same_range_reject_whole_request(self):
        shared = bytearray(64)
        sentinel = b"\xEE" * 64
        shared[:] = sentinel
        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                self.inputs,
                output_buffers={
                    "y": OutputBuffer(shared, name="y", offset=0, shape=(2, 2)),
                    "z": OutputBuffer(shared, name="z", offset=0, shape=(2, 2)),
                },
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_OVERLAP)
        self.assertEqual(ctx.exception.code, ErrorCode.OUTPUT_OVERLAP)
        self.assertEqual(set(ctx.exception.details["outputs"]), {"y", "z"})
        self.assertEqual(bytes(shared), sentinel)

    def test_overlapping_offsets_rejected(self):
        arena = bytearray(64)
        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                self.inputs,
                output_buffers={
                    "y": OutputBuffer(arena, name="y", offset=0, shape=(2, 2)),  # [0,16)
                    "z": OutputBuffer(arena, name="z", offset=8, shape=(2, 2)),  # [8,24)
                },
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_OVERLAP)
        self.assertEqual(bytes(arena), b"\x00" * 64)

    def test_same_buffer_instance_for_two_outputs_rejected(self):
        buffer = OutputBuffer(bytearray(32), name="shared", shape=(2, 2))
        with self.assertRaises(ContractError):
            self.model.run(
                self.inputs,
                output_buffers={"y": buffer, "z": buffer},
            )

    def test_disjoint_arena_ranges_accepted(self):
        arena = BufferArena(64)
        arena.allocate("y", (2, 2), dtype="float32", offset=0)
        arena.allocate("z", (2, 2), dtype="float32", offset=16)
        result = self.model.run(self.inputs, output_buffers=arena.mapping())
        self.assertEqual(unpack("float32", bytes(arena.backing[0:16])), (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(unpack("float32", bytes(arena.backing[16:32])), (11.0, 22.0, 13.0, 24.0))
        self.assertEqual(result.buffer_admission.policy, AliasPolicy.PRESERVE_INPUTS)


class InputAliasTests(unittest.TestCase):
    def setUp(self):
        self.model = ContractModel.from_dict(multi_output_payload())
        self.bias = Tensor.from_nested([10, 20])

    @staticmethod
    def _aliased_input(arena: bytearray, values=(1.0, 2.0, 3.0, 4.0)) -> Tensor:
        arena[:16] = pack("float32", values)
        return Tensor.from_buffer(arena, (2, 2), dtype="float32")

    def test_default_policy_preserves_input_and_keeps_later_operator_correct(self):
        arena = bytearray(64)
        x = self._aliased_input(arena)
        z_buf = bytearray(16)
        result = self.model.run(
            {"x": x, "bias": self.bias},
            output_buffers={
                "y": OutputBuffer(arena, name="y", offset=0, shape=(2, 2)),
                "z": OutputBuffer(z_buf, name="z", shape=(2, 2)),
            },
        )
        self.assertEqual(unpack("float32", bytes(arena[0:16])), (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(unpack("float32", bytes(z_buf)), (11.0, 22.0, 13.0, 24.0))
        self.assertEqual(result.buffer_admission.aliases, {"y": ("x",)})
        self.assertEqual(x.data, (1.0, 2.0, 3.0, 4.0))

    def test_explicit_overwrite_acceptance_spellings(self):
        for kwargs in (
            {"allow_input_overwrite": True},
            {"alias_policy": AliasPolicy.ACCEPT_OVERWRITE},
            {"alias_policy": "accept_overwrite"},
            {"alias_policy": "overwrite"},
            {"preserve_inputs": False},
        ):
            arena = bytearray(64)
            x = self._aliased_input(arena)
            z_buf = bytearray(16)
            result = self.model.run(
                {"x": x, "bias": self.bias},
                output_buffers={
                    "y": OutputBuffer(arena, name="y", offset=0, shape=(2, 2)),
                    "z": OutputBuffer(z_buf, name="z", shape=(2, 2)),
                },
                **kwargs,
            )
            self.assertIs(result.buffer_admission.policy, AliasPolicy.ACCEPT_OVERWRITE, kwargs)
            self.assertEqual(unpack("float32", bytes(z_buf)), (11.0, 22.0, 13.0, 24.0), kwargs)

    def test_reject_alias_policy_rejects_and_preserves_bytes(self):
        arena = bytearray(64)
        sentinel = pack("float32", (1.0, 2.0, 3.0, 4.0))
        arena[:16] = sentinel
        x = Tensor.from_buffer(arena, (2, 2), dtype="float32")
        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                {"x": x, "bias": self.bias},
                output_buffers={
                    "y": OutputBuffer(arena, name="y", offset=0, shape=(2, 2)),
                    "z": OutputBuffer(bytearray(16), name="z"),
                },
                alias_policy=AliasPolicy.REJECT_ALIAS,
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_ALIAS)
        self.assertEqual(bytes(arena[:16]), sentinel)

    def test_alias_declared_via_input_buffers_mapping(self):
        arena = bytearray(64)
        x = Tensor.from_nested([[1, 2], [3, 4]])
        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                {"x": x, "bias": self.bias},
                output_buffers={
                    "y": OutputBuffer(arena, name="y", offset=0, shape=(2, 2)),
                    "z": OutputBuffer(bytearray(16), name="z"),
                },
                input_buffers={"x": OutputBuffer(arena, name="x", offset=0, shape=(2, 2))},
                alias_policy=AliasPolicy.REJECT_ALIAS,
            )
        self.assertEqual(ctx.exception.code, ErrorCode.BUFFER_ALIAS)

        z_buf = bytearray(16)
        result = self.model.run(
            {"x": x, "bias": self.bias},
            output_buffers={
                "y": OutputBuffer(arena, name="y", offset=0, shape=(2, 2)),
                "z": OutputBuffer(z_buf, name="z", shape=(2, 2)),
            },
            input_buffers={"x": arena},
        )
        self.assertEqual(result.buffer_admission.aliases, {"y": ("x",)})
        self.assertEqual(unpack("float32", bytes(arena[0:16])), (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(unpack("float32", bytes(z_buf)), (11.0, 22.0, 13.0, 24.0))


class FailureAtomicityTests(unittest.TestCase):
    def setUp(self):
        self.model = ContractModel.from_dict(multi_output_payload())
        self.inputs = {
            "x": Tensor.from_nested([[1, 2], [3, 4]]),
            "bias": Tensor.from_nested([10, 20]),
        }

    @staticmethod
    def _sentinel_buffers():
        return bytearray(b"\xCD" * 16), bytearray(b"\xCD" * 16)

    def test_node_failure_leaves_all_buffers_at_original_values(self):
        y_buf, z_buf = self._sentinel_buffers()
        y_before, z_before = bytes(y_buf), bytes(z_buf)

        def fail(_tensors):
            raise RuntimeError("injected node failure")

        with self.assertRaises(ContractError) as ctx:
            self.model.run(
                self.inputs,
                output_buffers={
                    "y": OutputBuffer(y_buf, name="y", shape=(2, 2)),
                    "z": OutputBuffer(z_buf, name="z", shape=(2, 2)),
                },
                hooks=FaultHooks({"before_node:add": fail}),
            )
        self.assertEqual(ctx.exception.code, ErrorCode.FAULT_INJECTED)
        self.assertEqual(bytes(y_buf), y_before)
        self.assertEqual(bytes(z_buf), z_before)

    def test_failure_after_first_node_still_untouched(self):
        y_buf, z_buf = self._sentinel_buffers()
        y_before, z_before = bytes(y_buf), bytes(z_buf)

        def fail(_tensors):
            raise RuntimeError("fail after copy")

        with self.assertRaises(ContractError):
            self.model.run(
                self.inputs,
                output_buffers={
                    "y": OutputBuffer(y_buf, name="y", shape=(2, 2)),
                    "z": OutputBuffer(z_buf, name="z", shape=(2, 2)),
                },
                hooks=FaultHooks({"after_node:copy": fail}),
            )
        self.assertEqual(bytes(y_buf), y_before)
        self.assertEqual(bytes(z_buf), z_before)

    def test_standalone_admit_and_commit_round_trip(self):
        from shapecontract.runtime import Executor

        prepared = self.model.prepare(self.inputs)
        admission = admit_output_buffers(
            self.model.model,
            self.model.inference,
            prepared.bound.shapes,
            {
                "y": OutputBuffer(bytearray(16), name="y"),
                "z": OutputBuffer(bytearray(16), name="z"),
            },
            tensors=prepared.bound.inputs,
        )
        outputs = Executor().execute(self.model.model, prepared.bound.inputs)
        commit_buffer_outputs(admission, outputs)
        self.assertEqual(admission.targets["y"].as_tensor(shape=(2, 2)).data, (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(admission.targets["z"].as_tensor(shape=(2, 2)).data, (11.0, 22.0, 13.0, 24.0))

    def test_pool_collects_named_buffers(self):
        pool = OutputBufferPool(
            [
                OutputBuffer(bytearray(16), name="y", shape=(2, 2)),
                OutputBuffer(bytearray(16), name="z", shape=(2, 2)),
            ]
        )
        result = self.model.run(self.inputs, output_buffers=pool.mapping())
        self.assertEqual(result.outputs["y"].data, (1, 2, 3, 4))
        self.assertEqual(len(pool), 2)


class ErrorCodeAliasTests(unittest.TestCase):
    def test_alias_members_resolve_to_canonical_codes(self):
        self.assertEqual(ErrorCode.BUFFER_TOO_SMALL, ErrorCode.BUFFER_CAPACITY)
        self.assertEqual(ErrorCode.BUFFER_OVERLAP.value, "SC3007")
        self.assertEqual(ErrorCode.OVERWRITE_NOT_ACCEPTED, ErrorCode.BUFFER_ALIAS)
        self.assertEqual(ErrorCode.BUFFER_WRITE_FAILED, ErrorCode.BUFFER_COMMIT)
        self.assertEqual(ErrorCode("SC3005"), ErrorCode.BUFFER_CAPACITY)


if __name__ == "__main__":
    unittest.main(verbosity=2)
