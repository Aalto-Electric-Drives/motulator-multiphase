"""
Continuous-time models for multi-three-phase machine drives.

Peak-valued complex space vectors are used. The voltages and currents of the
three-phase sets are space vectors in the sets' own coordinates. The mechanical
system models, the machine parameter classes, the modulators, and the simulation
class of *motulator* are re-exported for convenience.

"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
from motulator.common.model import (
    ControlledConverter,
    Model,
    Subsystem,
    TwoLevelModulator,
)
from motulator.common.utils import abc2complex, complex2abc
from motulator.drive.model import (
    ZOH,
    CageImpedance,
    CarrierComparison,
    DriveSensors,
    ExternalRotorSpeed,
    InductionMachine,
    InductionMachineInvGammaPars,
    InductionMachinePars,
    MechanicalSystem,
    SaturatedSynchronousMachinePars,
    Sensor,
    Simulation,
    SpatialSaturatedSynchronousMachinePars,
    SynchronousMachine,
    SynchronousMachinePars,
    TwoMassMechanicalSystem,
)

from motulator_multiphase.utils import (
    MachinePars,
    default_set_angles,
    dms_matrix,
    to_parallel,
)

__all__ = [
    "ZOH",
    "CageImpedance",
    "CarrierComparison",
    "DriveSensors",
    "ExternalRotorSpeed",
    "InductionMachineInvGammaPars",
    "InductionMachinePars",
    "MechanicalSystem",
    "MultiThreePhaseConverter",
    "MultiThreePhaseDrive",
    "MultiThreePhaseMachine",
    "SaturatedSynchronousMachinePars",
    "Sensor",
    "Simulation",
    "SpatialSaturatedSynchronousMachinePars",
    "SynchronousMachinePars",
    "TwoMassMechanicalSystem",
]


# %%
@dataclass
class ConverterInputs:
    """Input variables."""

    q_c_ab: np.ndarray  # Switching states of the sets, shape (n_sets,)
    i_c_ab: np.ndarray  # Currents of the sets, shape (n_sets,)


@dataclass
class ConverterOutputs:
    """Output variables for interconnection."""

    u_c_ab: np.ndarray  # Voltages of the sets, shape (n_sets,)
    u_dc: float


class MultiThreePhaseConverter(ControlledConverter):
    """
    Lossless multi-three-phase converter with constant DC-bus voltage.

    The converter consists of `n_sets` three-phase converters sharing the DC bus. The
    switching states, voltages, and currents of each set are space vectors in the
    set's own coordinates. The duty ratios and the gate states of the legs are ordered
    set by set, `[a1, b1, c1, a2, ...]`. The modulator of *motulator* converts the
    duty ratios into the gate states, including the computational delay and the dead
    time. As in the three-phase converter, the switches are ideal except for the dead
    time: when a leg is blanked, its state is `(1 - sign(i))/2`. Gate blocking is not
    supported.

    Parameters
    ----------
    u_dc : float
        DC-bus voltage (V).
    n_sets : int, optional
        Number of three-phase sets, defaults to 2.
    modulator : TwoLevelModulator, optional
        Modulator of the legs, e.g., `ZOH` or `CarrierComparison` of *motulator*.
        Defaults to `ZOH()`, i.e., the switching-cycle averaged model without the dead
        time and with the computational delay of one sampling period.
    sign : Callable[[np.ndarray], np.ndarray], optional
        Function of the phase currents (A) determining the leg states during blanking,
        defaults to `np.sign`.

    """

    def __init__(
        self,
        u_dc: float,
        n_sets: int = 2,
        modulator: TwoLevelModulator[Any] | None = None,
        sign: Callable[[np.ndarray], np.ndarray] = np.sign,
    ) -> None:
        self.u_dc = u_dc
        self.n_sets = n_sets
        self.modulator = ZOH() if modulator is None else modulator
        self.sign = sign
        self.inp: ConverterInputs = ConverterInputs(
            q_c_ab=np.zeros(n_sets, dtype=complex),
            i_c_ab=np.zeros(n_sets, dtype=complex),
        )
        self.out: ConverterOutputs = ConverterOutputs(
            u_c_ab=np.zeros(n_sets, dtype=complex), u_dc=u_dc
        )
        self.state = None

    def set_gates(self, gates: np.ndarray) -> None:
        """Set the switching states based on the gate state of an interval."""
        q_abc, b_abc = gates
        s_abc = self.sign(complex2abc(self.inp.i_c_ab).T.ravel())
        q_abc = q_abc + 0.5 * b_abc * (1 - s_abc)
        self.inp.q_c_ab = abc2complex(np.reshape(q_abc, (self.n_sets, 3)).T)

    def set_outputs(self, t: float) -> None:
        """Set output variables."""
        self.out.u_c_ab = self.inp.q_c_ab * self.out.u_dc

    def post_process(self, ts: SimpleNamespace) -> None:
        """Arrange the set quantities to the shape (n_sets, N)."""
        ts.q_c_ab, ts.i_c_ab, ts.u_c_ab = ts.q_c_ab.T, ts.i_c_ab.T, ts.u_c_ab.T


# %%
@dataclass
class MachineInputs:
    """Input variables."""

    u_c_ab: np.ndarray  # Voltages of the sets, shape (n_sets,)
    w_M: float = 0.0


class MultiThreePhaseMachine(Subsystem):
    """
    Multi-three-phase machine model.

    The machine has `n_sets` three-phase winding sets. The model is based on the
    decoupled multi-stator (DMS) transformation, which maps the sets to the common mode
    (CM) and the differential modes (DMs) [#Rub2021]_, see
    :func:`~motulator_multiphase.utils.dms_matrix`. The CM is equivalent to a
    three-phase machine whose sets are connected in parallel. It is modeled by the
    three-phase machine model `cm` (`SynchronousMachine` or `InductionMachine`) with
    the parameters given by :func:`~motulator_multiphase.utils.to_parallel`. Each DM is
    a resistive-inductive circuit, consisting of the stator resistance and the leakage
    inductance `L_ls` of a set, which is not coupled to the other sets. The DMs produce
    no torque, and they are modeled in stationary coordinates. The states are those of
    the CM machine, followed by the DM flux linkages.

    Parameters
    ----------
    par : MachinePars
        Parameters of one three-phase set, when all sets carry equal currents.
    L_ls : float
        Leakage inductance (H) of a set, which is not coupled to the other sets.
    n_sets : int, optional
        Number of three-phase sets, defaults to 2.
    theta_sets : Sequence[float], optional
        Angles (rad) of the phases a of the sets, defaults to the asymmetrical
        arrangement, see :func:`~motulator_multiphase.utils.default_set_angles`.

    Notes
    -----
    The resistance of the DMs is the stator resistance `par.R_s` of a set, which is the
    same in the Γ and inverse-Γ models of the induction machine.

    References
    ----------
    .. [#Rub2021] Rubino, Dordevic, Armando, Bojoi, Levi, "A novel matrix transformation
       for decoupled control of modular multiphase PMSM drives," IEEE Trans. Power
       Electron., 2021, https://doi.org/10.1109/TPEL.2020.3043083

    """

    # The currents depend directly on the voltages through the core losses
    feedthrough = frozenset({"u_c_ab"})

    def __init__(
        self,
        par: MachinePars,
        L_ls: float,
        n_sets: int = 2,
        theta_sets: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        if theta_sets is None:
            theta_sets = default_set_angles(n_sets)
        if len(theta_sets) != n_sets:
            raise ValueError("The number of the set angles must equal n_sets")
        self.n_sets = n_sets
        self.theta_sets = np.asarray(theta_sets, dtype=float)
        self.R_s = par.R_s
        self.L_ls = L_ls
        # Maps the set vectors in their own coordinates to the CM and the DMs
        self.D = dms_matrix(n_sets) * np.exp(1j * self.theta_sets)
        par_cm = to_parallel(par, n_sets)
        self.cm: SynchronousMachine | InductionMachine
        if isinstance(par_cm, (InductionMachinePars, InductionMachineInvGammaPars)):
            self.cm = InductionMachine(par_cm)
        else:
            self.cm = SynchronousMachine(par_cm)
        # States of the CM machine, followed by the DM flux linkages
        self.angles = self.cm.angles
        self.state = SimpleNamespace(
            **vars(self.cm.state), psi_dm_ab=np.zeros(n_sets - 1, dtype=complex)
        )
        self.inp: MachineInputs = MachineInputs(u_c_ab=np.zeros(n_sets, dtype=complex))
        # Currents of the sets and the outputs of the parallel-connected machine
        self.out = SimpleNamespace(
            i_c_ab=np.zeros(n_sets, dtype=complex), **vars(self.cm.out)
        )
        self.set_outputs(0.0)

    def set_states(self, state_list: list[complex], index: int) -> int:
        """Set the states, also those of the CM machine."""
        self.cm.set_states(state_list, index)
        return super().set_states(state_list, index)

    def compute_currents(self, i_s_ab: Any, psi_dm_ab: Any) -> np.ndarray:
        """
        Compute the currents of the sets.

        Parameters
        ----------
        i_s_ab : complex | ndarray, shape (N,)
            Current (A) of the parallel-connected machine, i.e., `n_sets` times the CM.
        psi_dm_ab : ndarray, shape (n_sets - 1,) or (n_sets - 1, N)
            DM flux linkages (Vs).

        Returns
        -------
        ndarray, shape (n_sets,) or (n_sets, N)
            Currents (A) of the sets in their own coordinates.

        """
        i_modes = np.array([i_s_ab / self.n_sets, *(psi_dm_ab / self.L_ls)])
        return self.n_sets * self.D.conj().T @ i_modes

    def _set_cm_inputs(self) -> None:
        """Pass the CM voltage and the speed to the CM machine."""
        self.cm.inp.u_s_ab = complex(self.D[0] @ self.inp.u_c_ab)
        self.cm.inp.w_M = self.inp.w_M

    def set_outputs(self, t: float) -> None:
        """Set output variables."""
        self._set_cm_inputs()
        self.cm.set_outputs(t)
        for name, value in vars(self.cm.out).items():
            setattr(self.out, name, value)
        self.out.i_c_ab = self.compute_currents(self.out.i_s_ab, self.state.psi_dm_ab)

    def rhs(self, t: float) -> list[complex]:
        """Compute state derivatives."""
        # The mechanics may have updated the speed after set_outputs
        self._set_cm_inputs()
        u_dm_ab = self.D[1:] @ self.inp.u_c_ab
        d_psi_dm_ab = u_dm_ab - self.R_s * self.state.psi_dm_ab / self.L_ls
        return [*self.cm.rhs(t), *d_psi_dm_ab]

    def post_process(self, ts: SimpleNamespace) -> None:
        """
        Add the signals of the parallel-connected machine and of the DMs.

        The set quantities have the shape (n_sets, N) and the DM quantities
        (n_sets - 1, N).

        """
        ts.u_c_ab, ts.i_c_ab = ts.u_c_ab.T, ts.i_c_ab.T
        ts.u_s_ab = self.D[0] @ ts.u_c_ab
        self.cm.post_process(ts)
        ts.psi_dm_ab = ts.psi_dm_ab.T
        ts.i_dm_ab = ts.psi_dm_ab / self.L_ls


# %%
class MultiThreePhaseDrive[M: Subsystem](Model[MultiThreePhaseConverter]):
    """
    Continuous-time model of a multi-three-phase machine drive.

    Parameters
    ----------
    machine : MultiThreePhaseMachine
        Machine model.
    mechanics : Subsystem
        Mechanical system model, e.g., `MechanicalSystem`. It can be any subsystem whose
        input is the electromagnetic torque `tau_M` and whose outputs are the mechanical
        angular speed `w_M` and, with a position sensor, the mechanical angle `theta_M`
        of the rotor.
    converter : MultiThreePhaseConverter
        Converter model.
    sensors : DriveSensors, optional
        Sensors, see `DriveSensors`, defaults to ideal phase-current and DC-bus voltage
        sensors. Sensored control also needs the speed and position sensors. The current
        sensors measure the phase currents of all the sets, shape (3, n_sets), and
        cannot have a bandwidth.

    """

    def __init__(
        self,
        machine: MultiThreePhaseMachine,
        mechanics: M,
        converter: MultiThreePhaseConverter,
        sensors: DriveSensors | None = None,
    ) -> None:
        if machine.n_sets != converter.n_sets:
            raise ValueError("The machine and converter must have equal n_sets")
        self.machine = machine
        self.mechanics = mechanics
        self.sensors = DriveSensors() if sensors is None else sensors
        if self.sensors.i_c.state is not None:
            raise ValueError("The current sensors cannot have a bandwidth")
        subsystems: dict[str, Subsystem] = {
            "converter": converter,
            "machine": machine,
            "mechanics": mechanics,
            "i_c_sensor": self.sensors.i_c,
            "u_dc_sensor": self.sensors.u_dc,
        }
        connections = {
            ("machine", "u_c_ab"): ("converter", "u_c_ab"),
            ("machine", "w_M"): ("mechanics", "w_M"),
            ("converter", "i_c_ab"): ("machine", "i_c_ab"),
            ("mechanics", "tau_M"): ("machine", "tau_M"),
            ("i_c_sensor", "x"): ("machine", "i_c_ab"),
            ("u_dc_sensor", "x"): ("converter", "u_dc"),
        }
        if self.sensors.w_M is not None:
            subsystems["w_M_sensor"] = self.sensors.w_M
            connections[("w_M_sensor", "x")] = ("mechanics", "w_M")
        if self.sensors.theta_M is not None:
            if self.sensors.theta_M.state is not None:
                raise ValueError("The position sensor cannot have a bandwidth")
            subsystems["theta_M_sensor"] = self.sensors.theta_M
            connections[("theta_M_sensor", "x")] = ("mechanics", "theta_M")
        super().__init__(converter, subsystems, connections)
