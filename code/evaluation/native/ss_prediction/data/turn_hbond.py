"""Conservative directional DSSP hydrogen-bond label resolution.

Biopython DSSP tuple fields 8/9 and 12/13 are O->NH relative indices and energies.
Because only two O->NH slots are exposed, an absent pair is unknown, not negative.
"""
from dataclasses import dataclass
import math

DSSP_INDEX = 0
O_NH_SLOTS = ((8, 9), (12, 13))
DEFAULT_ENERGY_CUTOFF_KCAL_MOL = -0.5

@dataclass(frozen=True)
class HbondResolution:
    target: bool | None
    energy_kcal_mol: float | None
    slot: int | None
    reason: str

def resolve_o_i_to_nh_i3(acceptor_record, donor_dssp_index,
                         energy_cutoff=DEFAULT_ENERGY_CUTOFF_KCAL_MOL):
    """Resolve an explicitly listed O(i)->NH(i+3) pair.

    Caller must establish same-chain identity and exact HDF5 adjacency.
    An unlisted pair stays unknown because DSSP exposes only two O->NH slots.
    """
    try:
        acceptor_index = int(acceptor_record[DSSP_INDEX])
        donor_index = int(donor_dssp_index)
        cutoff = float(energy_cutoff)
    except (TypeError, ValueError, IndexError):
        return HbondResolution(None, None, None, "missing_or_invalid_dssp_index")
    if not math.isfinite(cutoff):
        return HbondResolution(None, None, None, "invalid_energy_cutoff")
    delta = donor_index - acceptor_index
    matches = []
    for slot, (relative_index, energy_index) in enumerate(O_NH_SLOTS, start=1):
        try:
            relative = int(acceptor_record[relative_index])
            energy = float(acceptor_record[energy_index])
        except (TypeError, ValueError, IndexError):
            continue
        if relative == delta and math.isfinite(energy):
            matches.append((energy, slot))
    if not matches:
        return HbondResolution(None, None, None, "target_pair_not_in_reported_dssp_o_nh_slots")
    energy, slot = min(matches)
    reason = "listed_energy_below_cutoff" if energy < cutoff else "listed_energy_at_or_above_cutoff"
    return HbondResolution(energy < cutoff, energy, slot, reason)


def kabsch_sander_energy_from_backbone(acceptor_c, acceptor_o, donor_n,
                                       donor_previous_c, donor_previous_o,
                                       nh_length=1.0):
    """Calculate one DSSP electrostatic pair energy from backbone coordinates.

    The donor H is placed nh_length from N along the preceding C-O vector
    pointing away from O, as in the classic DSSP construction. Returns None
    when coordinates, vector length, or pair distances are invalid.
    """
    import numpy as np
    try:
        c=np.asarray(acceptor_c,dtype=float); o=np.asarray(acceptor_o,dtype=float)
        n=np.asarray(donor_n,dtype=float); pc=np.asarray(donor_previous_c,dtype=float)
        po=np.asarray(donor_previous_o,dtype=float); length=float(nh_length)
    except (TypeError,ValueError):
        return None
    vectors=(c,o,n,pc,po)
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in vectors) or not math.isfinite(length) or length<=0:
        return None
    direction=pc-po
    norm=float(np.linalg.norm(direction))
    if norm<=1e-8:return None
    h=n+length*direction/norm
    r_on=float(np.linalg.norm(o-n));r_ch=float(np.linalg.norm(c-h))
    r_oh=float(np.linalg.norm(o-h));r_cn=float(np.linalg.norm(c-n))
    if min(r_on,r_ch,r_oh,r_cn)<=1e-8:return None
    energy=0.084*332.0*(1.0/r_on+1.0/r_ch-1.0/r_oh-1.0/r_cn)
    return energy if math.isfinite(energy) else None
