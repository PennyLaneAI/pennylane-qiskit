# Copyright 2021-2024 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""
This module contains tests qiskit devices for PennyLane IBMQ devices.
"""

from unittest.mock import Mock

import numpy as np
import pennylane as qp
import pytest
from pennylane.core import QuantumScript
from qiskit.providers import BackendV2
from qiskit_aer import noise
from qiskit_ibm_runtime.fake_provider import FakeManilaV2

from pennylane_qiskit import AerDevice
from pennylane_qiskit.qiskit_device_legacy import QiskitDeviceLegacy

# pylint: disable=protected-access, unused-argument, too-few-public-methods


class Configuration:
    def __init__(self, n_qubits, backend_name):
        self.n_qubits = n_qubits
        self.backend_name = backend_name
        self.noise_model = None
        self.method = "placeholder"

    def get(self, attribute, default=None):
        return getattr(self, attribute, default)


class MockedBackend(BackendV2):
    def __init__(self, num_qubits=10, name="mocked_backend"):
        super().__init__(name=name)
        self._options = Configuration(num_qubits, name)
        self._service = "SomeServiceProvider"
        self.name = name
        self._target = Mock()
        self._target.num_qubits = num_qubits

    def set_options(self, noise_model):
        self.options.noise_model = noise_model

    def _default_options(self):
        return {}

    @property
    def max_circuits(self):
        return 10

    def run(self, *args, **kwargs):
        return None

    @property
    def target(self):
        return self._target


test_transpile_options = [
    {},
    {"optimization_level": 2},
    {"optimization_level": 2, "seed_transpiler": 22},
]

test_device_options = [{}, {"optimization_level": 3}, {"optimization_level": 1}]
backend = MockedBackend()


class TestSupportForV2:
    """Tests compatibility with BackendV2"""

    def test_mocked_backend(self):
        """Test that device initializes with no error mocked"""
        dev = qp.device("qiskit.aer", wires=10, backend=backend)
        assert dev._backend == backend

    def test_fake_manila(self):
        """Test that device initializes with no error with V2 backends by Qiskit"""
        dev = qp.device("qiskit.aer", wires=5, backend=FakeManilaV2())

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=[0])
            qp.CNOT(wires=[0, 1])
            return qp.sample(qp.PauliZ(0))

        res = circuit(np.pi / 2)
        assert isinstance(res, np.ndarray)
        assert np.shape(res) == (1024,)


class TestProbabilities:
    """Tests for the probability function"""

    def test_probability_no_results(self):
        """Test that the probabilities function returns
        None if no job has yet been run."""
        dev = AerDevice(backend="aer_simulator_statevector", wires=1, shots=None)
        assert dev.probability() is None


@pytest.mark.parametrize("wires", [1, 2, 3])
@pytest.mark.parametrize("shots", [None])
@pytest.mark.parametrize("device_options", test_device_options)
class TestTranspilationOptionInitialization:
    """Tests for passing the transpilation options to qiskit at time of device
    initialization."""

    def test_device_with_transpilation_options(self, device, wires, device_options):
        """Test that the transpilation options must be persisted if provided."""
        dev = device(wires, device_options)
        assert dev.transpile_args == device_options

    @pytest.mark.parametrize("transpile_options", test_transpile_options)
    def test_transpilation_option_update(self, device, wires, device_options, transpile_options):
        """Test that the transpilation options are updated as expected."""
        dev = device(wires, device_options)
        assert dev.transpile_args == device_options
        dev.set_transpile_args(**transpile_options)
        assert dev.transpile_args == transpile_options


class TestAnalyticWarningHWSimulator:
    """Tests the warnings for when the analytic attribute of a device is set to true"""

    def test_warning_raised_for_hardware_backend_analytic_expval(self, recorder):
        """Tests that a warning is raised if the analytic attribute is true on
        hardware simulators when calculating the expectation"""

        dev = qp.device("qiskit.aer", backend="aer_simulator", wires=2)

        @qp.qnode(dev, shots=None)
        def circuit():
            qp.RX(np.pi / 2, wires=[0])
            return qp.expval(qp.PauliZ(0))

        with pytest.warns(
            UserWarning,
            match="The analytic calculation of "
            "expectations, variances and probabilities is only supported on "
            f"statevector backends, not on the {dev.backend.name}. Such statistics obtained from this "
            "device are estimates based on samples.",
        ):

            circuit()

    @pytest.mark.parametrize("method", ["unitary", "statevector"])
    def test_no_warning_raised_for_software_backend_analytic_expval(
        self, method, recorder, recwarn
    ):
        """Tests that no warning is raised if the analytic attribute is true on
        statevector simulators when calculating the expectation"""

        _ = qp.device("qiskit.aer", backend="aer_simulator", method=method, wires=2)

        # These simulators are being deprecated. Warnings are raised in Qiskit <1.1
        assert len(recwarn) == 0


class TestAerBackendOptions:
    """Test the backend options of Aer backends."""

    def test_backend_options_cleaned(self):
        """Test that the backend options are cleared upon new Aer device
        initialization."""
        noise_model = noise.NoiseModel()
        bit_flip = noise.pauli_error([("X", 1), ("I", 0)])

        # Create a noise model where the RX operation always flips the bit
        noise_model.add_all_qubit_quantum_error(bit_flip, ["rx"])

        dev = qp.device("qiskit.aer", wires=2, noise_model=noise_model)
        assert dev.backend.options.get("noise_model") is not None

        dev2 = qp.device("qiskit.aer", wires=2)
        assert dev2.backend.options.get("noise_model") is None


class TestExecutionAtOptimizationLevels:
    """Test that a known circuit returns the expected result at all
    optimization levels."""

    @pytest.mark.parametrize("optimization_level", [0, 1, 2, 3])
    def test_layout_at_optimization_levels(self, optimization_level):
        """Test circuit to detect layout problems in the circuit and observables."""

        fakebackend = FakeManilaV2()
        dev = qp.device(
            "qiskit.remote", wires=5, backend=fakebackend, optimization_level=optimization_level
        )

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(2)
            qp.CNOT([1, 4])
            return qp.expval(qp.PauliX(2))

        res = circuit()
        assert np.allclose(res, 1.0, atol=0.2)


@pytest.mark.parametrize("shots", [None])
class TestBatchExecution:
    """Tests for the batch_execute method."""

    with qp.core.AnnotatedQueue() as queue1:
        qp.PauliX(wires=0)
        _ = qp.expval(qp.PauliZ(wires=0)), qp.expval(qp.PauliZ(wires=1))

    tape1 = QuantumScript.from_queue(queue1)

    with qp.core.AnnotatedQueue() as queue2:
        qp.PauliX(wires=0)
        qp.expval(qp.PauliZ(wires=0))

    tape2 = QuantumScript.from_queue(queue2)

    @pytest.mark.parametrize("n_tapes", [1, 2, 3])
    def test_calls_to_execute(self, device, n_tapes, mocker):
        """Tests that only the device's dedicated batch execute method is
        called and not the general execute method."""

        dev = device(2)
        spy = mocker.spy(QiskitDeviceLegacy, "execute")

        tapes = [self.tape1] * n_tapes
        dev.batch_execute(tapes)

        # Check that QiskitDeviceLegacyLegacy.execute was not called
        assert spy.call_count == 0

    @pytest.mark.parametrize("n_tapes", [1, 2, 3])
    def test_calls_to_reset(self, n_tapes, mocker, device):
        """Tests that the device's reset method is called the correct number of
        times."""

        dev = device(2)
        spy = mocker.spy(QiskitDeviceLegacy, "reset")

        tapes = [self.tape1] * n_tapes
        dev.batch_execute(tapes)

        assert spy.call_count == n_tapes

    def test_result(self, device, tol):
        """Tests that the result has the correct shape and entry types."""
        dev = device(2)
        tapes = [self.tape1, self.tape2]
        res = dev.batch_execute(tapes)

        # We're calling device methods directly, need to reset before the next
        # execution
        dev.reset()
        tape1_expected = dev.execute(self.tape1)

        dev.reset()
        tape2_expected = dev.execute(self.tape2)

        assert len(res) == 2
        assert isinstance(res[0], tuple)
        assert len(res[0]) == 2
        assert np.allclose(qp.math.stack(res[0]), tape1_expected, atol=0)

        assert isinstance(res[1], np.ndarray)
        assert np.allclose(res[1], tape2_expected, atol=0)

    def test_result_no_tapes(self, device):
        """Tests that the result is correct when there are no tapes to execute."""
        dev = device(2)
        res = dev.batch_execute([])

        # We're calling device methods directly, need to reset before the next
        # execution
        dev.reset()
        assert not res

    def test_result_empty_tape(self, device, tol):
        """Tests that the result has the correct shape and entry types for
        empty tapes."""
        dev = device(2)

        empty_tape = QuantumScript()
        tapes = [empty_tape] * 3
        res = dev.batch_execute(tapes)

        # We're calling device methods directly, need to reset before the next
        # execution
        dev.reset()
        assert len(res) == 3
        assert np.allclose(res[0], dev.execute(empty_tape), atol=0)

    def test_num_executions_recorded(self, device):
        """Tests that the number of executions are recorded correctly.."""
        dev = device(2)
        tapes = [self.tape1, self.tape2]
        _ = dev.batch_execute(tapes)
        assert dev.num_executions == 1

    def test_barrier_tape(self, device, tol):
        """Tests that the barriers are accounted for during conversion."""
        dev = device(2)

        @qp.qnode(dev)
        def barrier_func():
            qp.Barrier([0, 1])
            return qp.state()

        res = barrier_func()
        tape = qp.workflow.construct_tape(barrier_func)()
        assert tape.operations[0] == qp.Barrier([0, 1])
        assert np.allclose(res, dev.batch_execute([tape]), atol=0)


class TestMidCircuitMeasurements:
    """Tests for mid-circuit measurements on QiskitDevice and RemoteDevice."""

    def test_mid_circuit_measurement_remote_device(self):
        """Test mid-circuit measurement with qiskit.remote and FakeManilaV2 backend."""
        backend = FakeManilaV2()
        dev = qml.device("qiskit.remote", wires=3, backend=backend)

        @qml.set_shots(1000)
        @qml.qnode(dev, mcm_method="one-shot")
        def circuit():
            qml.Hadamard(0)
            m = qml.measure(0)
            qml.cond(m == 1, qml.PauliX)(1)
            return qml.probs(wires=[0, 1])

        probs = circuit()
        assert len(probs) == 4
        # On a noisy backend, probs for 00 and 11 should dominate (~0.5 each)
        assert probs[0] > 0.3
        assert probs[3] > 0.3
        assert probs[1] < 0.1
        assert probs[2] < 0.1

    def test_mid_circuit_measurement_reset(self):
        """Test mid-circuit measurement with reset=True."""
        backend = FakeManilaV2()
        dev = qml.device("qiskit.remote", wires=2, backend=backend)

        @qml.set_shots(1000)
        @qml.qnode(dev, mcm_method="one-shot")
        def circuit():
            qml.PauliX(0)
            qml.measure(0, reset=True)
            return qml.probs(wires=[0])

        probs = circuit()
        assert probs[0] > 0.9

    def test_mid_circuit_measurement_deferred(self):
        """Test mid-circuit measurement with mcm_method='deferred'."""
        backend = FakeManilaV2()
        dev = qml.device("qiskit.remote", wires=3, backend=backend)

        @qml.set_shots(1000)
        @qml.qnode(dev, mcm_method="deferred")
        def circuit():
            qml.Hadamard(0)
            m = qml.measure(0)
            qml.cond(m == 1, qml.PauliX)(1)
            return qml.probs(wires=[0, 1])

        probs = circuit()
        assert probs[0] > 0.3
        assert probs[3] > 0.3

    def test_mid_circuit_measurement_complex_conditions(self):
        """Test mid-circuit measurements with complex conditions."""
        backend = FakeManilaV2()
        dev = qml.device("qiskit.remote", wires=3, backend=backend)

        @qml.set_shots(1000)
        @qml.qnode(dev, mcm_method="one-shot")
        def circuit():
            qml.Hadamard(0)
            qml.Hadamard(1)
            m0 = qml.measure(0)
            m1 = qml.measure(1)
            qml.cond(m0 == m1, qml.PauliX)(2)
            return qml.probs(wires=[0, 1, 2])

        probs = circuit()
        # States where m0==m1 (001 and 111) should have wire 2 == 1 (index 1 and index 7)
        # States where m0!=m1 (010 and 100) should have wire 2 == 0 (index 2 and index 4)
        assert probs[1] > 0.15
        assert probs[2] > 0.15
        assert probs[4] > 0.15
        assert probs[7] > 0.15

    def test_mid_circuit_measurement_custom_wires(self):
        """Test mid-circuit measurements with custom wire labels."""
        backend = FakeManilaV2()
        dev = qml.device("qiskit.remote", wires=["a", "b"], backend=backend)

        @qml.set_shots(1000)
        @qml.qnode(dev, mcm_method="one-shot")
        def circuit():
            qml.Hadamard("a")
            m = qml.measure("a")
            qml.cond(m == 1, qml.PauliX)("b")
            return qml.probs(wires=["a", "b"])

        probs = circuit()
        assert probs[0] > 0.3
        assert probs[3] > 0.3

