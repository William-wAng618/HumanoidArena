"""Compatibility shims for the IsaacLab release this project pins against.

IsaacLab is installed from an upstream release tag and is not tracked by this
repository, so behaviour we depend on cannot be fixed there. Anything patched
here should also be reported upstream.
"""

from __future__ import annotations

import inspect
import logging

logger = logging.getLogger(__name__)


def patch_articulation_friction_writeback() -> bool:
    """Restore joint friction write-back for Isaac Sim >= 5.0 on IsaacLab < 2.3.

    IsaacLab 2.2.0 `Articulation.write_joint_friction_coefficient_to_sim` fetches
    the friction properties, mutates the local copy, and returns without pushing
    them back to PhysX. On Isaac Sim >= 5.0 that branch is the only path for the
    static coefficient, so an actuator `friction` is silently dropped and the
    joints run with the material default instead.

    The drop only matters for a task that actually configures friction: only
    G129_CFG_MIMIC_LITE does (0.01 per joint group). That is why a mimic_lite
    episode recorded on a fixed IsaacLab diverges when replayed on an unfixed
    one - the error starts at 1e-6 rad and reaches 17.8 rad inside one episode.

    Upstream fixed this in 2.3.0 by calling `set_dof_friction_properties` after
    the mutation. Apply the same call here and leave 2.3.0+ untouched.

    Returns:
        True when the shim was installed.
    """
    try:
        from isaacsim.core.version import get_version
        from isaaclab.assets.articulation.articulation import Articulation
    except Exception as exc:  # pragma: no cover - simulation-only import
        logger.debug("Articulation friction shim skipped: %s", exc)
        return False

    original = Articulation.write_joint_friction_coefficient_to_sim
    if getattr(original, "_humanoidarena_friction_writeback", False):
        return False

    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        logger.warning("Cannot introspect the Articulation friction writer; shim skipped")
        return False

    if "set_dof_friction_properties" in source:
        # 2.3.0 and later already write the properties back.
        return False

    def patched(self, joint_friction_coeff, joint_ids=None, env_ids=None):
        result = original(self, joint_friction_coeff, joint_ids=joint_ids, env_ids=env_ids)
        # Only the Isaac Sim >= 5 branch in the original is missing the write-back;
        # below 5.0 it already calls set_dof_friction_coefficients and returns.
        if int(get_version()[2]) < 5:
            return result
        # _process_actuators_cfg calls us with env_ids omitted for every environment,
        # so the whole-tensor path is the common case; index only when narrowed.
        props = self.root_physx_view.get_dof_friction_properties()
        if env_ids is None:
            props[:, :, 0] = self._data.joint_friction_coeff.cpu()
            target = self._ALL_INDICES.cpu()
        else:
            env_index = env_ids.cpu()
            props[env_index, :, 0] = self._data.joint_friction_coeff[env_index, :].cpu()
            target = env_index
        self.root_physx_view.set_dof_friction_properties(props, indices=target)
        return result

    patched._humanoidarena_friction_writeback = True
    Articulation.write_joint_friction_coefficient_to_sim = patched
    logger.info(
        "Patched Articulation friction write-back (installed IsaacLab drops it for Isaac Sim >= 5.0)"
    )
    return True
