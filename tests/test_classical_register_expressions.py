# Copyright 2021-2024 Xanadu Quantum Technologies Inc.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for unequal-width classical register expressions."""

import operator

import pennylane as qp
import pytest
from pennylane_qiskit.converter import _expr_eval_clregs


@pytest.mark.parametrize("left_width,right_width", [(1, 3), (3, 1), (3, 3)])
@pytest.mark.parametrize("operation", [operator.and_, operator.or_, operator.xor])
def test_bitwise_register_widths(left_width, right_width, operation):
    """Bitwise results agree with integer operations, including high bits."""
    for left in range(2**left_width):
        for right in range(2**right_width):
            left_bits = [(left >> i) & 1 for i in range(left_width)]
            right_bits = [(right >> i) & 1 for i in range(right_width)]
            assert _expr_eval_clregs([left_bits, right_bits], operation, True) == operation(
                left, right
            )


@pytest.mark.parametrize("operation", [operator.lt, operator.le, operator.gt, operator.ge])
@pytest.mark.parametrize("left,right", [(1, 4), (4, 1), (1, 1)])
def test_register_comparison_order(operation, left, right):
    """Comparisons preserve the left and right operands."""
    left_bits = [(left >> i) & 1 for i in range(1 if left == 1 else 3)]
    right_width = 3 if left == right == 1 else right.bit_length()
    right_bits = [(right >> i) & 1 for i in range(right_width)]
    assert _expr_eval_clregs([left_bits, right_bits], operation) == operation(left, right)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("operation", [operator.and_, operator.or_, operator.xor])
def test_bitwise_measurement_values(reverse, operation):
    """Check symbolic mid-circuit measurements, not just plain integers."""
    dev = qp.device("default.qubit")

    @qp.qnode(dev)
    def circuit():
        qp.X(0)
        qp.X(2)
        registers = [[qp.measure(i) for i in range(3)], [qp.measure(3)]]
        if reverse:
            registers.reverse()
        return qp.expval(_expr_eval_clregs(registers, operation, True))

    assert circuit() == pytest.approx(operation(5, 0))
