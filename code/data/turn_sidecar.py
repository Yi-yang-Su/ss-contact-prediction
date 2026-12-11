import hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from ss_prediction.data.ss_mapping import SS8_LABELS
from ss_prediction.models.turn_multitask import (
    CIS_BOND_COUNT, GEOMETRY_DISTANCE_INDEX, GEOMETRY_TARGET_DIM, IGNORE_INDEX, TURN_TYPE_NAMES, encode_periodic_angle,
)

def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()

class TurnWindowSidecar:
    """Read normalized JSONL targets keyed by protein ID and exact sequence hash."""
    def __init__(self, path, classic_subtype_names=None, allow_missing_ids=False):
        self.path=Path(path)
        if not self.path.is_file(): raise FileNotFoundError(self.path)
        self.rows={}
        self.hash_by_id={}
        self.classic_subtype_names=tuple(classic_subtype_names or ())
        self.allow_missing_ids=bool(allow_missing_ids)
        if len(set(self.classic_subtype_names)) != len(self.classic_subtype_names): raise ValueError("classic subtype vocabulary contains duplicates")
        with self.path.open(encoding="utf-8") as f:
            for line_no,line in enumerate(f,1):
                if not line.strip(): continue
                row=json.loads(line); pid=str(row.get("protein_id","")).strip()
                sh=str(row.get("sequence_sha256","")).lower(); start=int(row.get("window_start_index0",-1))
                state=str(row.get("state","unknown")).lower(); typ=row.get("type18_or_other")
                if not pid or len(sh)!=64 or start<0: raise ValueError(f"{self.path}:{line_no}: invalid key fields")
                if state not in {"turn","non_turn","unknown"}: raise ValueError(f"{self.path}:{line_no}: invalid state")
                if state=="turn" and ("type18_or_other" not in row or (typ is not None and typ not in TURN_TYPE_NAMES)): raise ValueError(f"{self.path}:{line_no}: invalid subtype")
                if state!="turn" and typ not in (None,""): raise ValueError(f"{self.path}:{line_no}: subtype on non-turn/unknown")
                key=(pid,sh,start)
                if key in self.rows: raise ValueError(f"{self.path}:{line_no}: duplicate window {key}")
                if pid in self.hash_by_id and self.hash_by_id[pid]!=sh: raise ValueError(f"{self.path}:{line_no}: sequence hash conflict for {pid}")
                self.rows[key]=row; self.hash_by_id[pid]=sh

    def materialize(self, protein_id, sequence):
        pid=str(protein_id); sh=sequence_sha256(sequence)
        width=max(0,len(sequence)-3)
        if pid not in self.hash_by_id:
            if not self.allow_missing_ids: raise KeyError(f"no turn sidecar records for {pid}")
            p=np.full(width,IGNORE_INDEX,dtype=np.int64); t=p.copy(); classic=p.copy()
            g=np.zeros((width,GEOMETRY_TARGET_DIM),dtype=np.float32); gm=np.zeros((width,GEOMETRY_TARGET_DIM),dtype=np.bool_)
            hb=np.zeros(width,dtype=np.float32); hbm=np.zeros(width,dtype=np.bool_)
            cis=np.zeros((width,CIS_BOND_COUNT),dtype=np.float32); cism=np.zeros((width,CIS_BOND_COUNT),dtype=np.bool_)
            return {"turn_presence_labels":p,"turn_type_labels":t,"turn_classic_type_labels":classic,"turn_geometry_targets":g,"turn_geometry_mask":gm,"turn_hbond_targets":hb,"turn_hbond_mask":hbm,"turn_cis_targets":cis,"turn_cis_mask":cism}
        if self.hash_by_id[pid]!=sh: raise ValueError(f"exact sequence SHA256 mismatch for {pid}")
        p=np.full(width,IGNORE_INDEX,dtype=np.int64); t=np.full(width,IGNORE_INDEX,dtype=np.int64); classic=np.full(width,IGNORE_INDEX,dtype=np.int64)
        g=np.zeros((width,GEOMETRY_TARGET_DIM),dtype=np.float32); gm=np.zeros((width,GEOMETRY_TARGET_DIM),dtype=np.bool_)
        hb=np.zeros(width,dtype=np.float32); hbm=np.zeros(width,dtype=np.bool_)
        cis=np.zeros((width,CIS_BOND_COUNT),dtype=np.float32); cism=np.zeros((width,CIS_BOND_COUNT),dtype=np.bool_)
        for i in range(width):
            row=self.rows.get((pid,sh,i))
            if row is None or row.get("state","unknown")=="unknown": continue
            positive=row["state"]=="turn"; p[i]=int(positive)
            if positive and row["type18_or_other"] is not None:
                t[i]=TURN_TYPE_NAMES.index(row["type18_or_other"])
            classic_name=row.get("classic_type")
            if classic_name not in (None, ""):
                if not self.classic_subtype_names: raise ValueError("sidecar has classic_type labels but no frozen classic_subtype_names vocabulary")
                if classic_name not in self.classic_subtype_names: raise ValueError(f"classic subtype {classic_name!r} is outside the configured frozen vocabulary")
                classic[i]=self.classic_subtype_names.index(classic_name)
            geom=row.get("geometry") or {}
            angles=geom.get("phi_psi_deg",[])
            if isinstance(angles,list) and len(angles)==8:
                for j,v in enumerate(angles):
                    try: x=float(v)
                    except (TypeError,ValueError): continue
                    if math.isfinite(x):
                        start=2*j; g[i,start:start+2]=encode_periodic_angle(x); gm[i,start:start+2]=True
            try: x=float(geom.get("ca_i_i3_angstrom"))
            except (TypeError,ValueError): x=float("nan")
            if math.isfinite(x): g[i,GEOMETRY_DISTANCE_INDEX]=x/10.; gm[i,GEOMETRY_DISTANCE_INDEX]=True
            omega=geom.get("omega_deg",[])
            if isinstance(omega,list) and len(omega)==3:
                for j,v in enumerate(omega):
                    try: x=float(v)
                    except (TypeError,ValueError): continue
                    if math.isfinite(x):
                        start=17+2*j; g[i,start:start+2]=encode_periodic_angle(x); gm[i,start:start+2]=True
            if isinstance(row.get("hbond_i_i3"),bool):
                hb[i]=float(row["hbond_i_i3"]); hbm[i]=True
            flags=row.get("cis_peptide_flags")
            if isinstance(flags,list) and len(flags)==CIS_BOND_COUNT:
                for j,value in enumerate(flags):
                    if isinstance(value,bool): cis[i,j]=float(value); cism[i,j]=True
        return {"turn_presence_labels":p,"turn_type_labels":t,"turn_classic_type_labels":classic,"turn_geometry_targets":g,"turn_geometry_mask":gm,"turn_hbond_targets":hb,"turn_hbond_mask":hbm,"turn_cis_targets":cis,"turn_cis_mask":cism}

class DSSP8ResidueSidecar:
    """Exact-sequence, residue-level DSSP8 targets; null/unknown is IGNORE_INDEX."""
    def __init__(self, path, allow_missing_ids=False):
        self.path=Path(path)
        if not self.path.is_file(): raise FileNotFoundError(self.path)
        self.allow_missing_ids=bool(allow_missing_ids)
        self.rows={}
        with self.path.open(encoding="utf-8") as f:
            for line_no,line in enumerate(f,1):
                if not line.strip(): continue
                row=json.loads(line); pid=str(row.get("protein_id","")).strip(); sequence=str(row.get("sequence",""))
                sh=str(row.get("sequence_sha256","")).lower(); labels=row.get("dssp8_labels")
                if not pid or not sequence or sequence_sha256(sequence)!=sh: raise ValueError(f"{self.path}:{line_no}: invalid identity/hash")
                if not isinstance(labels,list) or len(labels)!=len(sequence): raise ValueError(f"{self.path}:{line_no}: label length mismatch")
                if pid in self.rows: raise ValueError(f"{self.path}:{line_no}: duplicate protein_id {pid}")
                encoded=[]
                for value in labels:
                    if value in (None, "", "?"): encoded.append(IGNORE_INDEX)
                    elif value in SS8_LABELS: encoded.append(SS8_LABELS.index(value))
                    else: raise ValueError(f"{self.path}:{line_no}: invalid DSSP8 label {value!r}")
                self.rows[pid]=(sh,sequence,encoded)

    def materialize(self, protein_id, sequence):
        pid=str(protein_id); sh=sequence_sha256(sequence)
        if pid not in self.rows:
            if not self.allow_missing_ids: raise KeyError(f"no DSSP8 sidecar record for {pid}")
            return {"dssp8_labels":np.full(len(sequence),IGNORE_INDEX,dtype=np.int64)}
        expected_hash,expected_sequence,encoded=self.rows[pid]
        if sh!=expected_hash or sequence!=expected_sequence: raise ValueError(f"exact DSSP8 sequence mismatch for {pid}")
        return {"dssp8_labels":np.asarray(encoded[:len(sequence)],dtype=np.int64)}


def collate_dssp8_targets(samples):
    if not samples: raise ValueError("empty DSSP8 target batch")
    width=max(len(s["dssp8_labels"]) for s in samples)
    padded=np.full((len(samples),width),IGNORE_INDEX,dtype=np.int64)
    for i,sample in enumerate(samples): padded[i,:len(sample["dssp8_labels"])]=sample["dssp8_labels"]
    return {"dssp8_labels":torch.as_tensor(padded,dtype=torch.long)}


def collate_turn_targets(samples):
    if not samples: raise ValueError("empty turn target batch")
    width=max(len(s["turn_presence_labels"]) for s in samples); b=len(samples)
    p=np.full((b,width),IGNORE_INDEX,dtype=np.int64); t=p.copy()
    classic=np.full((b,width),IGNORE_INDEX,dtype=np.int64)
    g=np.zeros((b,width,GEOMETRY_TARGET_DIM),np.float32); gm=np.zeros((b,width,GEOMETRY_TARGET_DIM),np.bool_)
    hb=np.zeros((b,width),np.float32); hbm=np.zeros((b,width),np.bool_)
    cis=np.zeros((b,width,CIS_BOND_COUNT),np.float32); cism=np.zeros((b,width,CIS_BOND_COUNT),np.bool_)
    for i,s in enumerate(samples):
        n=len(s["turn_presence_labels"])
        p[i,:n]=s["turn_presence_labels"]; t[i,:n]=s["turn_type_labels"]
        if "turn_classic_type_labels" in s: classic[i,:n]=s["turn_classic_type_labels"]
        g[i,:n]=s["turn_geometry_targets"]; gm[i,:n]=s["turn_geometry_mask"]
        hb[i,:n]=s["turn_hbond_targets"]; hbm[i,:n]=s["turn_hbond_mask"]
        cis[i,:n]=s["turn_cis_targets"]; cism[i,:n]=s["turn_cis_mask"]
    return {"turn_presence_labels":torch.as_tensor(p,dtype=torch.long),"turn_type_labels":torch.as_tensor(t,dtype=torch.long),"turn_classic_type_labels":torch.as_tensor(classic,dtype=torch.long),"turn_geometry_targets":torch.as_tensor(g,dtype=torch.float32),"turn_geometry_mask":torch.as_tensor(gm,dtype=torch.bool),"turn_hbond_targets":torch.as_tensor(hb,dtype=torch.float32),"turn_hbond_mask":torch.as_tensor(hbm,dtype=torch.bool),"turn_cis_targets":torch.as_tensor(cis,dtype=torch.float32),"turn_cis_mask":torch.as_tensor(cism,dtype=torch.bool)}
