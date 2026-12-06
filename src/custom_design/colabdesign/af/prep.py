import jax
import jax.numpy as jnp
import numpy as np
import re

from colabdesign.af.alphafold.data import pipeline, prep_inputs
from colabdesign.af.alphafold.common import protein, residue_constants
from colabdesign.af.alphafold.model.tf import shape_placeholders
from colabdesign.af.alphafold.model import config


from colabdesign.shared.protein import _np_get_cb, pdb_to_string
from colabdesign.shared.prep import prep_pos
from colabdesign.shared.utils import copy_dict
from colabdesign.shared.model import order_aa

import os


def _dgram_cce_weight():
  """Weight on the term that holds the fixed region, overridable for tuning."""
  try:
    return float(os.environ.get("PDJ_DGRAM_CCE_WEIGHT", "1.0"))
  except ValueError:
    return 1.0


resname_to_idx = residue_constants.resname_to_idx
idx_to_resname = dict((v,k) for k,v in resname_to_idx.items())

#################################################
# AF_PREP - input prep functions
#################################################
class _af_prep:

  def _prep_model(self, **kwargs):
    '''prep model'''
    if not hasattr(self,"_model") or self._cfg != self._model["runner"].config:
      self._cfg.model.global_config.subbatch_size = None
      self._model = self._get_model(self._cfg)
      if sum(self._lengths) > 384:
        self._cfg.model.global_config.subbatch_size = 4
        self._model["fn"] = self._get_model(self._cfg)["fn"]

    self._opt = copy_dict(self.opt)  
    self.restart(**kwargs)

  def _prep_features(self, num_res, num_seq=None, num_templates=1):
    '''process features'''
    if num_seq is None: num_seq = self._num
    return prep_input_features(L=num_res, N=num_seq, T=num_templates)

  def _prep_fixbb(self, pdb_filename, chain=None,
                  copies=1, repeat=False, homooligomer=False,
                  rm_template=False,
                  rm_template_seq=True,
                  rm_template_sc=True,
                  rm_template_ic=False,
                  fix_pos=None, ignore_missing=True, **kwargs):
    '''
    prep inputs for fixed backbone design
    ---------------------------------------------------
    if copies > 1:
      -homooligomer=True - input pdb chains are parsed as homo-oligomeric units
      -repeat=True       - tie the repeating sequence within single chain
    -rm_template_seq     - if template is defined, remove information about template sequence
    -fix_pos="1,2-10"    - specify which positions to keep fixed in the sequence
                           note: supervised loss is applied to all positions, use "partial" 
                           protocol to apply supervised loss to only subset of positions
    -ignore_missing=True - skip positions that have missing density (no CA coordinate)
    ---------------------------------------------------
    '''    
    # prep features
    self._pdb = prep_pdb(pdb_filename, chain=chain, ignore_missing=ignore_missing,
                         offsets=kwargs.pop("pdb_offsets",None),
                         lengths=kwargs.pop("pdb_lengths",None))

    self._len = self._pdb["residue_index"].shape[0]
    self._lengths = [self._len]

    # feat dims
    num_seq = self._num
    res_idx = self._pdb["residue_index"]
    
    # get [pos]itions of interests    
    if fix_pos is not None and fix_pos != "":
      self._pos_info = prep_pos(fix_pos, **self._pdb["idx"])
      self.opt["fix_pos"] = self._pos_info["pos"]

    if homooligomer and chain is not None and copies == 1:
      copies = len(chain.split(","))
      
    # repeat/homo-oligomeric support
    if copies > 1:

      if repeat or homooligomer:
        self._len = self._len // copies
        if "fix_pos" in self.opt:
          self.opt["fix_pos"] = self.opt["fix_pos"][self.opt["fix_pos"] < self._len]

      if repeat:
        self._lengths = [self._len * copies]
        block_diag = False

      else:
        self._lengths = [self._len] * copies
        block_diag = not self._args["use_multimer"]

        res_idx = repeat_idx(res_idx[:self._len], copies)
        num_seq = (self._num * copies + 1) if block_diag else self._num
        self.opt["weights"].update({"i_pae":0.0, "i_con":0.0})

      self._args.update({"copies":copies, "repeat":repeat, "homooligomer":homooligomer, "block_diag":block_diag})
      homooligomer = not repeat
    else:
      self._lengths = self._pdb["lengths"]

    # configure input features
    self._inputs = self._prep_features(num_res=sum(self._lengths), num_seq=num_seq)
    self._inputs["residue_index"] = res_idx
    self._inputs["batch"] = make_fixed_size(self._pdb["batch"], num_res=sum(self._lengths))
    self._inputs.update(get_multi_id(self._lengths, homooligomer=homooligomer))

    # configure options/weights
    self.opt["weights"].update({"dgram_cce":1.0, "rmsd":0.0, "fape":0.0, "con":0.0})
    self._wt_aatype = self._inputs["batch"]["aatype"][:self._len]

    # configure template [opt]ions
    rm,L = {},sum(self._lengths)
    for n,x in {"rm_template":    rm_template,
                "rm_template_seq":rm_template_seq,
                "rm_template_sc": rm_template_sc}.items():
      rm[n] = np.full(L,False)
      if isinstance(x,str):
        rm[n][prep_pos(x,**self._pdb["idx"])["pos"]] = True
      else:
        rm[n][:] = x
    self.opt["template"]["rm_ic"] = rm_template_ic
    self._inputs.update(rm)
  
    self._prep_model(**kwargs)
    
  def _prep_hallucination(self, length=100, copies=1, repeat=False, **kwargs):
    '''
    prep inputs for hallucination
    ---------------------------------------------------
    if copies > 1:
      -repeat=True - tie the repeating sequence within single chain
    ---------------------------------------------------
    '''
    
    # define num copies (for repeats/ homo-oligomers)
    if not repeat and copies > 1 and not self._args["use_multimer"]:
      (num_seq, block_diag) = (self._num * copies + 1, True)
    else:
      (num_seq, block_diag) = (self._num, False)
    
    self._args.update({"repeat":repeat,"block_diag":block_diag,"copies":copies})
      
    # prep features
    self._len = length
    
    # set weights
    self.opt["weights"].update({"con":1.0})
    if copies > 1:
      if repeat:
        offset = 1
        self._lengths = [self._len * copies]
        self._args["repeat"] = True
      else:
        offset = 50
        self._lengths = [self._len] * copies
        self.opt["weights"].update({"i_pae":0.0, "i_con":1.0})
        self._args["homooligomer"] = True
      res_idx = repeat_idx(np.arange(length), copies, offset=offset)
    else:
      self._lengths = [self._len]
      res_idx = np.arange(length)
    
    # configure input features
    self._inputs = self._prep_features(num_res=sum(self._lengths), num_seq=num_seq)
    self._inputs["residue_index"] = res_idx
    self._inputs.update(get_multi_id(self._lengths, homooligomer=True))

    self._prep_model(**kwargs)

  def _prep_binder(self, pdb_filename,
                   target_chain="A", binder_len=50,                                         
                   rm_target = False,
                   rm_target_seq = False,
                   rm_target_sc = False,
                   
                   # if binder_chain is defined
                   binder_chain=None,
                   rm_binder=True,
                   rm_binder_seq=True,
                   rm_binder_sc=True,
                   rm_template_ic=False,
                                      
                   hotspot=None, ignore_missing=True, **kwargs):
    '''
    prep inputs for binder design
    ---------------------------------------------------
    -binder_len = length of binder to hallucinate (option ignored if binder_chain is defined)
    -binder_chain = chain of binder to redesign
    -use_binder_template = use binder coordinates as template input
    -rm_template_ic = use target and binder coordinates as seperate template inputs
    -hotspot = define position/hotspots on target
    -rm_[binder/target]_seq = remove sequence info from template
    -rm_[binder/target]_sc  = remove sidechain info from template
    -ignore_missing=True - skip positions that have missing density (no CA coordinate)
    ---------------------------------------------------
    '''
    redesign = binder_chain is not None
    rm_binder = not kwargs.pop("use_binder_template", not rm_binder)
    
    self._args.update({"redesign":redesign})

    # get pdb info
    target_chain = kwargs.pop("chain",target_chain) # backward comp
    chains = f"{target_chain},{binder_chain}" if redesign else target_chain
    im = [True] * len(target_chain.split(",")) 
    if redesign: im += [ignore_missing] * len(binder_chain.split(","))

    self._pdb = prep_pdb(pdb_filename, chain=chains, ignore_missing=im)
    res_idx = self._pdb["residue_index"]

    if redesign:
      self._target_len = sum([(self._pdb["idx"]["chain"] == c).sum() for c in target_chain.split(",")])
      self._binder_len = sum([(self._pdb["idx"]["chain"] == c).sum() for c in binder_chain.split(",")])
    else:
      self._target_len = self._pdb["residue_index"].shape[0]
      self._binder_len = binder_len
      res_idx = np.append(res_idx, res_idx[-1] + np.arange(binder_len) + 50)
    
    self._len = self._binder_len
    self._lengths = [self._target_len, self._binder_len]

    # gather hotspot info
    if hotspot is not None:
      self.opt["hotspot"] = prep_pos(hotspot, **self._pdb["idx"])["pos"]

    if redesign:
      # binder redesign
      self._wt_aatype = self._pdb["batch"]["aatype"][self._target_len:]
      self.opt["weights"].update({"dgram_cce":1.0, "rmsd":0.0, "fape":0.0,
                                  "con":0.0, "i_con":0.0, "i_pae":0.0})
    else:
      # binder hallucination
      self._pdb["batch"] = make_fixed_size(self._pdb["batch"], num_res=sum(self._lengths))
      self.opt["weights"].update({"plddt":0.1, "con":0.0, "i_con":1.0, "i_pae":0.0})

    # configure input features
    self._inputs = self._prep_features(num_res=sum(self._lengths), num_seq=1)
    self._inputs["residue_index"] = res_idx
    self._inputs["batch"] = self._pdb["batch"]
    self._inputs.update(get_multi_id(self._lengths))

    # configure template rm masks
    (T,L,rm) = (self._lengths[0],sum(self._lengths),{})
    rm_opt = {
              "rm_template":    {"target":rm_target,    "binder":rm_binder},
              "rm_template_seq":{"target":rm_target_seq,"binder":rm_binder_seq},
              "rm_template_sc": {"target":rm_target_sc, "binder":rm_binder_sc}
             }
    for n,x in rm_opt.items():
      rm[n] = np.full(L,False)
      for m,y in x.items():
        if isinstance(y,str):
          rm[n][prep_pos(y,**self._pdb["idx"])["pos"]] = True
        else:
          if m == "target": rm[n][:T] = y
          if m == "binder": rm[n][T:] = y
        
    # set template [opt]ions
    self.opt["template"]["rm_ic"] = rm_template_ic
    self._inputs.update(rm)

    self._prep_model(**kwargs)

  def _prep_partial(self, pdb_filename, chain=None, length=None,
                    copies=1, repeat=False, homooligomer=False,
                    pos=None, fix_pos=None, use_sidechains=False, atoms_to_exclude=None,
                    rm_template=False,
                    rm_template_seq=False,
                    rm_template_sc=False,
                    rm_template_ic=False, 
                    ignore_missing=True, **kwargs):
    '''
    prep input for partial hallucination
    ---------------------------------------------------
    -length=100 - total length of protein (if different from input PDB)
    -pos="1,2-10" - specify which positions to apply supervised loss to
    -use_sidechains=True - add a sidechain supervised loss to the specified positions
      -atoms_to_exclude=["N","C","O"] (for sc_rmsd loss, specify which atoms to exclude)
    -rm_template_seq - if template is defined, remove information about template sequence
    -ignore_missing=True - skip positions that have missing density (no CA coordinate)
    ---------------------------------------------------    
    '''    
    # prep features
    self._pdb = prep_pdb(pdb_filename, chain=chain, ignore_missing=ignore_missing,
                   offsets=kwargs.pop("pdb_offsets",None),
                   lengths=kwargs.pop("pdb_lengths",None))

    self._pdb["len"] = sum(self._pdb["lengths"])

    self._len = self._pdb["len"] if length is None else length
    self._lengths = [self._len]

    # feat dims
    num_seq = self._num
    res_idx = np.arange(self._len)
    
    # get [pos]itions of interests
    if pos is None:
      self.opt["pos"] = self._pdb["pos"] = np.arange(self._pdb["len"])
      self._pos_info = {"length":np.array([self._pdb["len"]]), "pos":self._pdb["pos"]}    
    else:
      self._pos_info = prep_pos(pos, **self._pdb["idx"])
      self.opt["pos"] = self._pdb["pos"] = self._pos_info["pos"]

    if homooligomer and chain is not None and copies == 1:
      copies = len(chain.split(","))

    # repeat/homo-oligomeric support
    if copies > 1:
      
      if repeat or homooligomer:
        self._len = self._len // copies
        self._pdb["len"] = self._pdb["len"] // copies
        self.opt["pos"] = self._pdb["pos"][self._pdb["pos"] < self._pdb["len"]]

        # repeat positions across copies
        self._pdb["pos"] = repeat_pos(self.opt["pos"], copies, self._pdb["len"])

      if repeat:
        self._lengths = [self._len * copies]
        block_diag = False

      else:
        self._lengths = [self._len] * copies
        block_diag = not self._args["use_multimer"]

        num_seq = (self._num * copies + 1) if block_diag else self._num
        res_idx = repeat_idx(np.arange(self._len), copies)

        self.opt["weights"].update({"i_pae":0.0, "i_con":1.0})

      self._args.update({"copies":copies, "repeat":repeat, "homooligomer":homooligomer, "block_diag":block_diag})
      homooligomer = not repeat

    # configure input features
    self._inputs = self._prep_features(num_res=sum(self._lengths), num_seq=num_seq)
    self._inputs["residue_index"] = res_idx
    self._inputs["batch"] = jax.tree_util.tree_map(lambda x:x[self._pdb["pos"]], self._pdb["batch"])     
    self._inputs.update(get_multi_id(self._lengths, homooligomer=homooligomer))

    # configure options/weights
    self.opt["weights"].update({"dgram_cce":1.0, "rmsd":0.0, "fape":0.0, "con":1.0}) 
    self._wt_aatype = self._pdb["batch"]["aatype"][self.opt["pos"]]

    # configure sidechains
    self._args["use_sidechains"] = use_sidechains
    if use_sidechains:
      self._sc = {"batch":prep_inputs.make_atom14_positions(self._inputs["batch"]),
                  "pos":get_sc_pos(self._wt_aatype, atoms_to_exclude)}
      self.opt["weights"].update({"sc_rmsd":0.1, "sc_fape":0.1})
      self.opt["fix_pos"] = np.arange(self.opt["pos"].shape[0])      
      self._wt_aatype_sub = self._wt_aatype
      
    elif fix_pos is not None and fix_pos != "":
      sub_fix_pos = []
      sub_i = []
      pos = self.opt["pos"].tolist()
      for i in prep_pos(fix_pos, **self._pdb["idx"])["pos"]:
        if i in pos:
          sub_i.append(i)
          sub_fix_pos.append(pos.index(i))
      self.opt["fix_pos"] = np.array(sub_fix_pos)
      self._wt_aatype_sub = self._pdb["batch"]["aatype"][sub_i]
      
    elif kwargs.pop("fix_seq",False):
      self.opt["fix_pos"] = np.arange(self.opt["pos"].shape[0])
      self._wt_aatype_sub = self._wt_aatype

    self.opt["template"].update({"rm_ic":rm_template_ic})
    self._inputs.update({"rm_template":     rm_template,
                         "rm_template_seq": rm_template_seq,
                         "rm_template_sc":  rm_template_sc})
  
    self._prep_model(**kwargs)

  def _prep_partial_binder(self,
                          pdb_filename,
                          target_chain,              # e.g. "B"
                          binder_chain,              # e.g. "A"
                          binder_fixed_pos=None,     # e.g. "A1-50,A101-120" - positions to keep fixed
                          target_fixed_pos=None,     # e.g. "B1-200" - positions on target to fix (default: all)

                          # template and sequence control
                          use_templates=True,        # constrain via template geometry
                          fix_seq=True,              # fix sequence in constrained regions

                          # template removal options
                          rm_target=False,           # remove target template
                          rm_target_seq=False,       # remove target sequence from template
                          rm_target_sc=False,        # remove target sidechains from template
                          rm_binder=False,           # remove binder template (for fixed positions)
                          rm_binder_seq=False,       # remove binder sequence from template
                          rm_binder_sc=False,        # remove binder sidechains from template
                          rm_template_ic=False,      # separate template inputs for target/binder

                          use_sidechains=False,
                          hotspot=None,              # target hotspot residues
                          ignore_missing=True,
                          redesign=True,
                          region_lengths=None,       # Absolute length of each variable region, N to C [15, 40]
                          length_adjustments=None,   # Superseded by region_lengths [0,0,3,0]
                          terminal_extensions=None,  # Superseded by region_lengths [5, 8]
                          mask_rebuilt_region=False, # drop input coordinates over designable positions
                          target_crop_pos=None,      # target residues to keep in the model, e.g. "A25-109"
                          target_crop_radius=None,   # or: keep target residues within this many A of the binder
                          **kwargs):
      """
      Prepare inputs for partial binder redesign with both target and binder defined.
      Allows masking specific residues while keeping others flexible for design.

      Parameters:
      -----------
      pdb_filename : str
          Path to input PDB file containing target-binder complex
      target_chain : str
          Chain ID(s) for target protein (e.g., "B" or "B,C")
      binder_chain : str
          Chain ID for binder protein (e.g., "A")
      binder_fixed_pos : str, optional
          Positions on binder to keep fixed (e.g., "A1-50,A101-120")
          If None, all binder positions are variable/designable
      target_fixed_pos : str, optional
          Positions on target to keep fixed (default: all target positions)
      fix_seq : bool
          If True, fix sequence at fixed positions; if False, allow sequence design
      use_templates : bool
          Use template geometry from PDB to constrain structure
      hotspot : str, optional
          Target hotspot residues to focus interface design (e.g., "B10,B15-20")
      redesign : bool, optional
          If True, enable redesign mode for binder
      target_crop_pos : str, optional
          Target residues to keep in the model (e.g. "A25-109"). Residues outside the
          selection are removed from the AlphaFold2 input and retained only as coordinates
          for the exclusion term. If None, the whole target is given to the model.
      target_crop_radius : float, optional
          Alternative to target_crop_pos: keep target residues with a heavy atom within this
          many Angstroms of a binder heavy atom in the input complex.
      """

      self._args.update({"redesign":redesign})

      # 1) Load PDB and parse chains
      chains = f"{target_chain},{binder_chain}"
      self._pdb = prep_pdb(pdb_filename, chain=chains, ignore_missing=ignore_missing)

      if target_fixed_pos is not None:
          print("target_fixed_pos is ignored: the binder loss supervises binder rows only, "
                "so there is nothing on the target for it to hold. Use target_crop_pos or "
                "target_crop_radius to choose which target residues the model sees.")

      # 2) Crop the target. Dropped residues leave the model entirely and come back as
      # coordinates for the exclusion term, so the binder still has to avoid their volume.
      self._pdb, self._excluded_target_xyz, self._removed_target_ca = crop_target_context(
          self._pdb, target_chain, binder_chain,
          crop_pos=target_crop_pos, crop_radius=target_crop_radius)

      res_idx = self._pdb["residue_index"]

      # Calculate chain lengths
      self._target_len = sum([(self._pdb["idx"]["chain"] == c).sum() for c in target_chain.split(",")])
      original_binder_len = sum([(self._pdb["idx"]["chain"] == c).sum() for c in binder_chain.split(",")])

      # Binder fixed positions (default: None, all flexible)
      if binder_fixed_pos is not None:
          binder_pos_info = prep_pos(binder_fixed_pos, **self._pdb["idx"])
          # Adjust indices to be relative to start of binder (after target)
          binder_fixed_indices_absolute = binder_pos_info["pos"]
          binder_fixed_indices_relative = binder_fixed_indices_absolute - self._target_len

          # A spec that resolves to nothing has to be refused here. prep_pos turns a
          # reversed range like "45-20" into range(45, 21) -- empty -- and raises
          # nothing, so no fixed mask and no opt["fix_pos"] were set and
          # BinderDesigner._motif_positions returned "", which left ProteinMPNN free to
          # rewrite the motif as well. The run was a de novo run filed as a partial one.
          # The upstream check only asks that `positions` be a non-empty *string*, which
          # "1-45,60-50" is.
          if len(binder_fixed_indices_relative) == 0:
              raise ValueError(
                  f"positions {binder_fixed_pos!r} resolves to no residue of the binder "
                  f"chain. A reversed range such as '45-20' parses to an empty set "
                  f"rather than failing, so nothing would be held fixed and the "
                  f"trajectory would be de novo design under a partial label. Write "
                  f"each range low-to-high."
              )

          # Create a modified pos_info with relative indices for variable region calculation
          binder_pos_info_relative = {"pos": binder_fixed_indices_relative}
      else:
          binder_fixed_indices_relative = np.array([], dtype=int)
          binder_pos_info_relative = {"pos": binder_fixed_indices_relative}

      # 3) Resize the variable regions, which also remaps the fixed positions
      if (region_lengths is not None or length_adjustments is not None
              or terminal_extensions is not None):
          if region_lengths is not None:
              print(f"Applying region lengths: {region_lengths}")
          if length_adjustments is not None:
              print(f"Applying length adjustments: {length_adjustments}")
          if terminal_extensions is not None:
              print(f"Applying terminal extensions: {terminal_extensions}")
          region_mapping = calculate_variable_region_mapping(
              original_binder_len,
              binder_pos_info_relative,
              length_adjustments,
              terminal_extensions,
              region_lengths=region_lengths,
          )
          self._binder_len = region_mapping['new_binder_len']

          # Store mapping for later use
          self._region_mapping = region_mapping
          binder_fixed_indices = region_mapping['fixed_positions_new']
      else:
          self._binder_len = original_binder_len
          self._region_mapping = None
          binder_fixed_indices = binder_fixed_indices_relative

      self._len = self._binder_len  # primary design length is binder
      self._lengths = [self._target_len, self._binder_len]

      # 3) Create masks
      total_len = sum(self._lengths)

      # Target mask: first target_len positions
      target_mask = np.zeros(total_len, dtype=bool)
      target_mask[:self._target_len] = True

      # Binder masks
      binder_mask = np.zeros(total_len, dtype=bool)
      binder_mask[self._target_len:] = True

      # Fixed binder positions
      binder_fixed_mask = np.zeros(total_len, dtype=bool)
      if len(binder_fixed_indices) > 0:
          binder_fixed_mask[self._target_len + binder_fixed_indices] = True

      # Variable binder positions (designable)
      binder_variable_mask = binder_mask & (~binder_fixed_mask)

      # Nothing designable: every binder row is fixed. The optimiser then samples from an
      # all-zero distribution and dies on "probabilities contain NaN" in the semigreedy
      # stage, four stages and several GPU-minutes in. Refuse here, before the model builds.
      if not binder_variable_mask.any():
          raise ValueError(
              f"`positions` fixes all {self._binder_len} binder residues, so there is no "
              "position left to design. Partial hallucination rebuilds whatever `positions` "
              "does not name: either narrow `positions`, or give at least one variable "
              "region a non-zero length in `region_lengths`."
          )

      # Reference distances for the anchor term: from each FIXED binder residue's CA to each
      # removed target residue's CA, as they stand in the input complex. Cropping deletes the
      # distance relationships that pin the binder's orientation against the whole target -- a
      # small rotation against the kept fragment is a large displacement measured against the
      # full one -- and these are those relationships, kept as numbers rather than as tokens.
      # Only the fixed residues are restrained, so the rebuilt window keeps its design freedom.
      self._anchor = None
      if len(self._removed_target_ca) and binder_fixed_mask.any():
          if self._region_mapping is not None:
              print("Anchor term skipped: binder length was adjusted, so the fixed binder rows no "
                    "longer line up with the input coordinates the reference distances come from.")
          else:
              fixed_rows = np.where(binder_fixed_mask)[0]
              ca_ok = self._pdb["batch"]["all_atom_mask"][fixed_rows, 1] > 0
              fixed_rows = fixed_rows[ca_ok]
              if len(fixed_rows):
                  b_ca = self._pdb["batch"]["all_atom_positions"][fixed_rows, 1].astype(np.float32)
                  d_ref = np.sqrt(((b_ca[:, None, :] - self._removed_target_ca[None, :, :]) ** 2)
                                  .sum(-1)).astype(np.float32)
                  self._anchor = {"rows": fixed_rows.astype(np.int32),
                                  "d_ref": d_ref,
                                  "xyz": self._removed_target_ca}
                  print(f"Anchor reference: {len(fixed_rows)} fixed binder residues against "
                        f"{len(self._removed_target_ca)} removed target residues "
                        f"({d_ref.size} reference distances)")

      # 4) Configure input features and residue indexing
      # Update residue indices to account for length changes
      if self._region_mapping is not None:
          # Build new residue index array
          # Target part stays the same
          target_res_idx = res_idx[:self._target_len]

          # Binder part needs to be reconstructed
          binder_res_idx_new = np.arange(self._binder_len) + target_res_idx[-1] + 50

          # Combine target and new binder indices
          res_idx = np.concatenate([target_res_idx, binder_res_idx_new])

          # Build batch features with template data only for fixed positions
          # Create empty batch for full length
          total_len_new = sum(self._lengths)

          # Initialize empty batch
          batch_new = {
              'aatype': np.full(total_len_new, -1, dtype=int),  # -1 for unknown
              'all_atom_positions': np.zeros((total_len_new, 37, 3)),
              'all_atom_mask': np.zeros((total_len_new, 37)),
          }

          # Copy target data
          for key in batch_new.keys():
              if key in self._pdb["batch"]:
                  batch_new[key][:self._target_len] = self._pdb["batch"][key][:self._target_len]

          # Copy binder fixed position data
          old_positions = self._region_mapping['fixed_positions_old']
          new_positions = self._region_mapping['fixed_positions_new']

          for old_idx, new_idx in zip(old_positions, new_positions):
              old_idx_absolute = self._target_len + old_idx
              new_idx_absolute = self._target_len + new_idx
              for key in batch_new.keys():
                  if key in self._pdb["batch"]:
                      batch_new[key][new_idx_absolute] = self._pdb["batch"][key][old_idx_absolute]

          self._inputs = self._prep_features(num_res=total_len_new, num_seq=1)
          self._inputs["residue_index"] = res_idx
          self._inputs["batch"] = batch_new
      else:
          # No length adjustments - use original approach
          self._inputs = self._prep_features(num_res=total_len, num_seq=1)
          self._inputs["residue_index"] = res_idx
          if mask_rebuilt_region:
              # batch supplies both the distogram target and the template features, so zeroing
              # all_atom_mask here removes designable positions from supervision and from the
              # model's input. aatype -1 one-hots to all zeros.
              batch_masked = {k: np.array(v, copy=True) for k, v in self._pdb["batch"].items()}
              var_idx = np.where(binder_variable_mask)[0]
              if "aatype" in batch_masked:
                  batch_masked["aatype"][var_idx] = -1
              if "all_atom_positions" in batch_masked:
                  batch_masked["all_atom_positions"][var_idx] = 0.0
              if "all_atom_mask" in batch_masked:
                  batch_masked["all_atom_mask"][var_idx] = 0.0
              print(f"Masking {len(var_idx)} rebuilt binder positions from template and distogram target")
              self._inputs["batch"] = batch_masked
          else:
              self._inputs["batch"] = self._pdb["batch"]

      self._inputs.update(get_multi_id(self._lengths))

      # Store wild-type sequence for fixed positions
      if fix_seq:
          if self._region_mapping is not None:
              # With length adjustments, we need to handle this differently
              # We'll set wt_aatype based on the NEW binder structure
              # The batch_new already has the correct aatype for fixed positions
              self._wt_aatype = self._inputs["batch"]["aatype"][self._target_len:]
              # Positions to fix in the binder (using new indices)
              if len(binder_fixed_indices) > 0:
                  self.opt["fix_pos"] = binder_fixed_indices
                  # Get aatype from new batch for fixed positions
                  self._wt_aatype_sub = self._inputs["batch"]["aatype"][self._target_len + binder_fixed_indices]
          else:
              # Original behavior when no length adjustments
              self._wt_aatype = self._pdb["batch"]["aatype"][self._target_len:]
              # Positions to fix in the binder
              if len(binder_fixed_indices) > 0:
                  self.opt["fix_pos"] = binder_fixed_indices
                  self._wt_aatype_sub = self._pdb["batch"]["aatype"][self._target_len + binder_fixed_indices]

      # 5) Configure template removal masks
      total_len_actual = sum(self._lengths)
      (T, L, rm) = (self._target_len, total_len_actual, {})
      rm_opt = {
          "rm_template":     {"target": rm_target,     "binder": rm_binder},
          "rm_template_seq": {"target": rm_target_seq, "binder": rm_binder_seq},
          "rm_template_sc":  {"target": rm_target_sc,  "binder": rm_binder_sc}
      }

      for n, x in rm_opt.items():
          rm[n] = np.full(L, False)
          for m, y in x.items():
              if isinstance(y, str):
                  rm[n][prep_pos(y, **self._pdb["idx"])["pos"]] = True
              else:
                  if m == "target":
                      rm[n][:T] = y
                  if m == "binder":
                      rm[n][T:] = y

      # 6) Set options and weights
      self.opt["template"]["rm_ic"] = rm_template_ic
      self._inputs.update(rm)

      # Gather hotspot info
      if hotspot is not None:
          try:
              self.opt["hotspot"] = prep_pos(hotspot, **self._pdb["idx"])["pos"]
          except AssertionError as exc:
              # hotspots are read against the cropped structure, so a crop that removes one
              # surfaces here as a missing residue rather than as anything about the crop
              if len(self._excluded_target_xyz):
                  raise ValueError(
                      f"hotspot {hotspot} names a residue the target crop removed ({exc}). "
                      "Widen target_crop_pos / target_crop_radius, or drop the hotspot."
                  ) from exc
              raise

      # Set weights for partial binder redesign
      self.opt["weights"].update({
          # Holds the fixed region against i_con, which pulls the binder onto the target. The two
          # are only comparable now that dgram_cce is normalised per pair; before that it was ~95x
          # larger and the interface terms had no influence. Set PDJ_DGRAM_CCE_WEIGHT to retune.
          "dgram_cce": _dgram_cce_weight() if use_templates else 0.0,
          "rmsd": 0.0,                                   # backbone RMSD
          "fape": 0.0,                                   # frame-aligned point error
          "plddt": 0.1,                                  # binder confidence
          "con": 0.0,                                    # intra-binder contacts
          "i_con": 1.0,                                  # inter-chain contacts (target-binder)
          "i_pae": 0.01,                                 # inter-chain PAE
      })

      # Store masks for use in loss functions
      self.opt["masks"] = {
          "target": target_mask,
          "binder": binder_mask,
          "binder_fixed": binder_fixed_mask,
          "binder_variable": binder_variable_mask,
      }

      # 7) Finalize model preparation
      self._prep_model(**kwargs)



#######################
# utils
#######################
def crop_target_context(pdb, target_chain, binder_chain, crop_pos=None, crop_radius=None):
  """Reduce the target to the residues the model is given, and return the rest as coordinates.

  Every AlphaFold2 token costs the same, so the only way to make a design step cheaper is to
  hand it fewer residues. The residues dropped here leave the model entirely; their heavy-atom
  coordinates are returned so a steric term can still keep the binder out of their volume at
  the cost of one distance matrix rather than attention over the tokens.

  Selection is by explicit residue range (``crop_pos``, e.g. "A25-109") or by distance from the
  binder in the input complex (``crop_radius``, in Angstroms). Binder rows are never dropped.

  Returns (pdb, excluded_xyz, removed_ca), where pdb is the same structure with the dropped target
  rows removed from every per-residue array, excluded_xyz has shape (n_atoms, 3) and is the
  heavy-atom cloud the steric term uses, and removed_ca has shape (n_residues, 3) and is one CA
  per dropped residue, which is what the anchor term restrains distances to. With neither argument
  set, the structure is returned unchanged and both arrays are empty.
  """
  chain = pdb["idx"]["chain"]
  target_chains = [c.strip() for c in target_chain.split(",")]
  binder_chains = [c.strip() for c in binder_chain.split(",")]
  is_target = np.isin(chain, target_chains)

  if crop_pos is not None and crop_radius is not None:
    raise ValueError("set target_crop_pos or target_crop_radius, not both")

  _EMPTY = (np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32))
  if crop_pos is None and crop_radius is None:
    return (pdb,) + _EMPTY

  pos, mask = pdb["batch"]["all_atom_positions"], pdb["batch"]["all_atom_mask"]

  if crop_pos is not None:
    selected = np.zeros(len(chain), dtype=bool)
    selected[prep_pos(crop_pos, **pdb["idx"])["pos"]] = True
    if np.any(selected & ~is_target):
      raise ValueError("target_crop_pos selected a residue outside the target chain(s)")
    keep = ~is_target | selected
  else:
    if crop_radius <= 0:
      raise ValueError("target_crop_radius must be positive")
    is_binder = np.isin(chain, binder_chains)
    binder_xyz = pos[is_binder][mask[is_binder] > 0]
    # one distance matrix over heavy atoms, then the minimum per target residue
    t_rows = np.where(is_target)[0]
    t_xyz = pos[t_rows][mask[t_rows] > 0]
    t_owner = np.repeat(t_rows, (mask[t_rows] > 0).sum(axis=1))
    near = np.zeros(len(chain), dtype=bool)
    if len(binder_xyz) and len(t_xyz):
      r2 = float(crop_radius) ** 2
      # chunked so the broadcast intermediate stays bounded on large targets
      for lo in range(0, len(t_xyz), 4096):
        block = t_xyz[lo:lo + 4096]
        d2 = ((block[:, None, :] - binder_xyz[None, :, :]) ** 2).sum(-1).min(axis=1)
        near[np.unique(t_owner[lo:lo + 4096][d2 <= r2])] = True
    keep = ~is_target | near

  dropped = is_target & ~keep
  if not dropped.any():
    return (pdb,) + _EMPTY
  if not (is_target & keep).any():
    raise ValueError("the target crop kept no target residues; widen it")

  excluded_xyz = pos[dropped][mask[dropped] > 0].astype(np.float32)
  # One CA per dropped residue, for the anchor term. CA is atom 1 of the atom37 layout and is
  # present wherever the residue was resolved; residues without one are left out of both the
  # coordinates and the reference distances, so they simply carry no restraint.
  drop_rows = np.where(dropped)[0]
  has_ca = mask[drop_rows, 1] > 0
  removed_ca = pos[drop_rows[has_ca], 1].astype(np.float32)

  out = {"batch": {k: v[keep] for k, v in pdb["batch"].items()},
         "residue_index": pdb["residue_index"][keep],
         "idx": {"residue": pdb["idx"]["residue"][keep],
                 "chain": pdb["idx"]["chain"][keep]}}
  if "cb_feat" in pdb:
    out["cb_feat"] = {k: v[keep] for k, v in pdb["cb_feat"].items()}
  out["lengths"] = [int((out["idx"]["chain"] == c).sum())
                    for c in target_chains + binder_chains]

  print(f"Target cropped: {int((is_target & keep).sum())} of {int(is_target.sum())} residues "
        f"kept in the model, {int(dropped.sum())} dropped and held as {len(excluded_xyz)} "
        f"heavy atoms for the exclusion term and {len(removed_ca)} CA for the anchor term")
  return out, excluded_xyz, removed_ca


def binder_region_slots(original_binder_len, fixed_pos):
    """Split a partial design's binder chain into fixed segments and variable slots.

    A design that keeps N fixed segments has exactly N+1 variable slots: a flank at
    each end, plus one gap between each consecutive pair of segments. A flank the
    input chain does not have is a slot of length 0, which is what lets one key
    describe both growing a new terminus and resizing a region that already exists.

    Returns ``(segments, slot_lengths)``, where segments are inclusive
    ``(start, end)`` index pairs into the input chain and ``slot_lengths`` holds the
    input length of each slot, N to C.
    """
    if len(fixed_pos) == 0:
        return [], [int(original_binder_len)]

    segments = []
    start = int(fixed_pos[0])
    for i, pos in enumerate(fixed_pos):
        last = i == len(fixed_pos) - 1
        if last or fixed_pos[i + 1] != pos + 1:
            segments.append((start, int(pos)))
            if not last:
                start = int(fixed_pos[i + 1])

    slot_lengths = [segments[0][0]]
    for (_, prev_end), (next_start, _) in zip(segments, segments[1:]):
        slot_lengths.append(next_start - prev_end - 1)
    slot_lengths.append(int(original_binder_len) - segments[-1][1] - 1)
    return segments, slot_lengths


def _slot_label(index, count):
    """Name a variable slot for an error message or the region table."""
    if index == 0:
        return "N-terminal flank"
    if index == count - 1:
        return "C-terminal flank"
    return f"gap {index}"


def _slots_from_region_lengths(region_lengths, slot_lengths_old):
    """Read absolute slot lengths off ``region_lengths``, where None keeps the input."""
    if len(region_lengths) != len(slot_lengths_old):
        wanted = ", ".join(
            f"{_slot_label(i, len(slot_lengths_old))} ({was} residues)"
            for i, was in enumerate(slot_lengths_old))
        raise ValueError(
            f"region_lengths has {len(region_lengths)} entries but `positions` leaves "
            f"{len(slot_lengths_old)} variable region(s). One entry per region, N to C: "
            f"{wanted}. Use null to leave a region at its input length."
        )
    return [was if wanted is None else int(wanted)
            for wanted, was in zip(region_lengths, slot_lengths_old)]


def _slots_from_legacy_adjustments(length_adjustments, terminal_extensions,
                                   slot_lengths_old, original_binder_len):
    """Read slot lengths off the superseded ``length_adjustments``/``terminal_extensions``.

    An extension replaces the flank outside the outermost segment rather than adding
    to it, so it may only be used where that flank is empty. A 60-mer with a motif at
    20-29 and ``[5, 8]`` came out at 23 residues, not 73, discarding fifty of them, so
    that combination is refused rather than built. ``length_adjustments`` carries a
    delta for each remaining region, in order.
    """
    n_ext, c_ext = (0, 0) if terminal_extensions is None else terminal_extensions
    count = len(slot_lengths_old)

    dropped = []
    if n_ext != 0 and slot_lengths_old[0] > 0:
        dropped.append(f"{slot_lengths_old[0]} residue(s) before the first fixed position")
    if c_ext != 0 and count > 1 and slot_lengths_old[-1] > 0:
        dropped.append(f"{slot_lengths_old[-1]} residue(s) after the last fixed position")
    if dropped:
        raise ValueError(
            f"terminal_extensions={list(terminal_extensions)} would discard "
            + " and ".join(dropped)
            + f" of the {original_binder_len}-residue binder, because an extension "
            "replaces the flank outside the outermost fixed segment. Either extend "
            "`positions` to reach the end(s) of the binder chain, set that side's "
            "extension to 0 to keep the flank as a designable region, or state every "
            "region's length with `region_lengths` instead."
        )

    # An extension fills its slot outright; every other slot takes the next delta. A
    # flank the input does not have takes neither, which is why the two keys cannot
    # express the slot count on their own.
    taken = []
    slot_lengths_new = []
    for i, was in enumerate(slot_lengths_old):
        ext = n_ext if i == 0 else c_ext if i == count - 1 else 0
        if ext != 0:
            slot_lengths_new.append(int(ext))
        elif was > 0:
            taken.append(i)
            slot_lengths_new.append(was)
        else:
            slot_lengths_new.append(0)

    if length_adjustments is None:
        return slot_lengths_new
    if len(length_adjustments) != len(taken):
        wanted = [(_slot_label(i, count), slot_lengths_old[i]) for i in taken]
        raise ValueError(
            f"length_adjustments has {len(length_adjustments)} values but there are "
            f"{len(taken)} variable regions to adjust (excluding terminal extensions). "
            f"Expected adjustments for: {wanted}"
        )
    for delta, i in zip(length_adjustments, taken):
        slot_lengths_new[i] += int(delta)
    return slot_lengths_new


def calculate_variable_region_mapping(original_binder_len, fixed_positions_parsed,
                                      length_adjustments=None, terminal_extensions=None,
                                      *, region_lengths=None):
    """
    Calculate the mapping between old and new binder positions.

    Args:
        original_binder_len: Original length of the binder
        fixed_positions_parsed: Parsed fixed positions from prep_pos (dict with 'pos' key)
        region_lengths: Absolute length of each variable region, N to C, one entry per
            region, with None keeping a region at its input length (e.g. [15, 40]).
            This supersedes the two arguments below, which it cannot be combined with.
        length_adjustments: Superseded. Per-region length deltas (e.g., [0, 3, 0])
        terminal_extensions: Superseded. ``[N-terminal, C-terminal]`` residues that
            replace the flank outside the outermost fixed segment (e.g., [5, 8])

    Returns:
        dict with:
            - 'new_binder_len': New total binder length
            - 'fixed_positions_new': New indices for fixed positions in the adjusted structure
            - 'fixed_positions_old': Old indices for fixed positions (template coordinates)
            - 'variable_regions': List of tuples (start, end) for each variable region in new structure
    """
    if length_adjustments is None and terminal_extensions is None and region_lengths is None:
        # No adjustments, return identity mapping
        return {
            'new_binder_len': original_binder_len,
            'fixed_positions_new': fixed_positions_parsed['pos'],
            'fixed_positions_old': fixed_positions_parsed['pos'],
            'variable_regions': []
        }

    if region_lengths is not None and (length_adjustments is not None
                                       or terminal_extensions is not None):
        raise ValueError(
            "region_lengths cannot be combined with length_adjustments or "
            "terminal_extensions: they count the variable regions differently, so a "
            "config that sets both describes two different binders. region_lengths "
            "states every region's length on its own."
        )

    # Indices within the binder chain, so a numbering gap in the input PDB does not
    # appear here: two segments the author numbered apart are adjacent if the residues
    # between them were never modelled.
    # unique, not just sorted: overlapping ranges in `positions` ("1-45,45-100") repeat a
    # residue, and the repeat split the region layout at that index and emitted the old
    # residue into two new rows. The binder came out one residue longer than its input,
    # everything C-terminal of the motif shifted by one, and the distogram loss was asked
    # to place two residues at one point. resolve_binder_len repeats this arithmetic, so
    # the trajectory name agreed and the built-length guard saw nothing wrong.
    fixed_pos = np.unique(fixed_positions_parsed['pos'])
    segments, slot_lengths_old = binder_region_slots(original_binder_len, fixed_pos)

    if region_lengths is not None:
        slot_lengths_new = _slots_from_region_lengths(region_lengths, slot_lengths_old)
    else:
        slot_lengths_new = _slots_from_legacy_adjustments(
            length_adjustments, terminal_extensions, slot_lengths_old,
            original_binder_len)

    # A delta larger than the region it shrinks used to invert the region and return a
    # shorter binder with the motif misplaced, without raising.
    for i, length in enumerate(slot_lengths_new):
        if length < 0:
            raise ValueError(
                f"{_slot_label(i, len(slot_lengths_new))} would be {length} residues "
                f"long (it is {slot_lengths_old[i]} in the input). A variable region "
                "cannot be shorter than nothing."
            )

    print(f"Binder regions: {len(segments)} fixed segment(s), "
          f"{len(slot_lengths_new)} variable region(s)")
    for i, (was, now) in enumerate(zip(slot_lengths_old, slot_lengths_new)):
        label = _slot_label(i, len(slot_lengths_new))
        changed = "" if was == now else f"  <- was {was}"
        print(f"  region {i} ({label}): {now} residues{changed}")

    fixed_positions_new = []
    fixed_positions_old = []
    variable_regions_new = []
    new_pos = 0

    # Slot i sits before segment i, and the last slot after the final segment.
    for i, segment in enumerate(segments + [None]):
        length = slot_lengths_new[i]
        if length > 0:
            variable_regions_new.append((new_pos, new_pos + length))
            new_pos += length
        if segment is None:
            continue
        for old_pos in range(segment[0], segment[1] + 1):
            fixed_positions_old.append(old_pos)
            fixed_positions_new.append(new_pos)
            new_pos += 1

    print(f"Binder length: {original_binder_len} -> {new_pos} residues "
          f"({sum(end - start + 1 for start, end in segments)} kept fixed)")

    return {
        'new_binder_len': new_pos,
        'fixed_positions_new': np.array(fixed_positions_new),
        'fixed_positions_old': np.array(fixed_positions_old),
        'variable_regions': variable_regions_new
    }


def binder_fixed_pos_spec(positions, binder_chain):
    """``positions`` as ``prep_pos`` wants it: every range prefixed with the chain.

    ``prep_pos`` resolves a range against a chain, so it needs 'A27-88' and not '27-88',
    and it reads that chain as the single leading character. The settings file names
    binder positions without the chain, because the chain is already given by
    ``binder_chain``.

    A prefix naming anything but a binder chain is refused. Such a prefix used to be
    left alone, which sent the range to the target's rows -- and because the naming path
    and prep both resolved it that way, the length guard saw no disagreement and the
    motif was built out of target residues. An unprefixed range needs one binder chain
    to belong to, so a multi-chain binder spells the chain out for every range: the
    whole of ``binder_chain`` interpolated in front of a range used to produce 'A,C1-45',
    which ``prep_pos`` reads as all of chain A plus C1-45.
    """
    if not positions:
        return None
    chains = [c for c in (part.strip() for part in (binder_chain or "").split(",")) if c]
    spec = []
    for part in positions.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        if stripped[0].isalpha():
            if stripped[0] not in chains:
                raise ValueError(
                    f"`positions` range {stripped!r} names chain {stripped[0]!r}, which is "
                    f"not a binder chain (binder_chain={binder_chain!r}). `positions` names "
                    "the binder residues to hold fixed, so a target range here would hold "
                    "target residues and call them the binder's motif. Drop the prefix to "
                    "mean the binder chain, or name a binder chain."
                )
            spec.append(stripped)
        elif len(chains) == 1:
            spec.append(f"{chains[0]}{stripped}")
        else:
            raise ValueError(
                f"`positions` range {stripped!r} carries no chain prefix and binder_chain "
                f"is {binder_chain!r}, naming {len(chains)} chains, so there is no single "
                "chain to attach it to. Prefix every range with its binder chain."
            )
    return ",".join(spec)


def resolve_binder_len(pdb_filename, target_chain, binder_chain, binder_fixed_pos=None,
                       length_adjustments=None, terminal_extensions=None,
                       region_lengths=None):
    """The binder length a partial or redesign trajectory will build, before any model exists.

    ``_prep_binder`` and ``_prep_partial_binder`` settle this only once a set of
    AlphaFold2 parameters has been loaded, which is far too late for the trajectory name:
    the name is what the resume check and the concurrent-job claim key on, and it used to
    carry a length drawn from ``lengths`` that described the input and not the design. Both
    prep paths compute the length the way this does, and both refuse a trajectory whose
    built length disagrees with what the caller derived, so a change to one must reach here.

    ``ignore_missing`` is True for every chain in both prep paths -- a scalar in
    ``_prep_partial_binder`` and an all-True list in ``_prep_binder``, which ``prep_pdb``
    broadcasts identically -- so it is fixed rather than exposed.

    The target crop is deliberately skipped. It removes target residues only, so it cannot
    change the binder's residue count; and because ``prep_pos`` resolves positions by chain
    and residue number, subtracting each case's own target length gives the same
    binder-relative indices cropped or not.
    """
    pdb = prep_pdb(pdb_filename, chain=f"{target_chain},{binder_chain}", ignore_missing=True)
    original_binder_len = sum(
        (pdb["idx"]["chain"] == c).sum() for c in binder_chain.split(","))

    if (length_adjustments is None and terminal_extensions is None
            and region_lengths is None):
        return int(original_binder_len)

    if binder_fixed_pos is None:
        fixed_relative = np.array([], dtype=int)
    else:
        target_len = sum(
            (pdb["idx"]["chain"] == c).sum() for c in target_chain.split(","))
        fixed_relative = prep_pos(binder_fixed_pos, **pdb["idx"])["pos"] - target_len

    mapping = calculate_variable_region_mapping(
        original_binder_len, {"pos": fixed_relative},
        length_adjustments, terminal_extensions, region_lengths=region_lengths)
    return int(mapping["new_binder_len"])


def repeat_idx(idx, copies=1, offset=50):
  idx_offset = np.repeat(np.cumsum([0]+[idx[-1]+offset]*(copies-1)),len(idx))
  return np.tile(idx,copies) + idx_offset

def repeat_pos(pos, copies, length):
  return (np.repeat(pos,copies).reshape(-1,copies) + np.arange(copies) * length).T.flatten()

def prep_pdb(pdb_filename, chain=None,
             offsets=None, lengths=None,
             ignore_missing=False):
  '''extract features from pdb'''

  def add_cb(batch):
    '''add missing CB atoms based on N,CA,C'''
    p,m = batch["all_atom_positions"], batch["all_atom_mask"]
    atom_idx = residue_constants.atom_order
    atoms = {k:p[...,atom_idx[k],:] for k in ["N","CA","C"]}
    cb = atom_idx["CB"]
    cb_atoms = _np_get_cb(**atoms, use_jax=False)
    cb_mask = np.prod([m[...,atom_idx[k]] for k in ["N","CA","C"]],0)
    batch["all_atom_positions"][...,cb,:] = np.where(m[:,cb,None], p[:,cb,:], cb_atoms)
    batch["all_atom_mask"][...,cb] = (m[:,cb] + cb_mask) > 0
    return {"atoms":batch["all_atom_positions"][:,cb],"mask":cb_mask}

  if isinstance(chain,str) and "," in chain:
    chains = chain.split(",")
  elif not isinstance(chain,list):
    chains = [chain]

  o,last = [],0
  residue_idx, chain_idx = [],[]
  full_lengths = []

  # go through each defined chain  
  for n,chain in enumerate(chains):
    pdb_str = pdb_to_string(pdb_filename, chains=chain, models=[1])
    protein_obj = protein.from_pdb_string(pdb_str, chain_id=chain)
    batch = {'aatype': protein_obj.aatype,
             'all_atom_positions': protein_obj.atom_positions,
             'all_atom_mask': protein_obj.atom_mask,
             'residue_index': protein_obj.residue_index}

    cb_feat = add_cb(batch) # add in missing cb (in the case of glycine)
    
    im = ignore_missing[n] if isinstance(ignore_missing,list) else ignore_missing
    if im:
      r = batch["all_atom_mask"][:,0] == 1
      batch = jax.tree_util.tree_map(lambda x:x[r], batch)
      residue_index = batch["residue_index"] + last

    else:
      # pad values
      offset = 0 if offsets is None else (offsets[n] if isinstance(offsets,list) else offsets)
      r = offset + (protein_obj.residue_index - protein_obj.residue_index.min())
      length = (r.max()+1) if lengths is None else (lengths[n] if isinstance(lengths,list) else lengths)    
      def scatter(x, value=0):
        shape = (length,) + x.shape[1:]
        y = np.full(shape, value, dtype=x.dtype)
        y[r] = x
        return y

      batch = {"aatype":scatter(batch["aatype"],-1),
               "all_atom_positions":scatter(batch["all_atom_positions"]),
               "all_atom_mask":scatter(batch["all_atom_mask"]),
               "residue_index":scatter(batch["residue_index"],-1)}
      
      residue_index = np.arange(length) + last
    
    last = residue_index[-1] + 50
    o.append({"batch":batch,
              "residue_index": residue_index,
              "cb_feat":cb_feat})
    
    residue_idx.append(batch.pop("residue_index"))
    chain_idx.append([chain] * len(residue_idx[-1]))
    full_lengths.append(len(residue_index))

  # concatenate chains
  o = jax.tree_util.tree_map(lambda *x:np.concatenate(x,0),*o)
  
  # save original residue and chain index
  o["idx"] = {"residue":np.concatenate(residue_idx), "chain":np.concatenate(chain_idx)}
  o["lengths"] = full_lengths
  return o

def make_fixed_size(feat, num_res, num_seq=1, num_templates=1):
  '''pad input features'''
  shape_schema = {k:v for k,v in config.CONFIG.data.eval.feat.items()}

  pad_size_map = {
      shape_placeholders.NUM_RES: num_res,
      shape_placeholders.NUM_MSA_SEQ: num_seq,
      shape_placeholders.NUM_EXTRA_SEQ: 1,
      shape_placeholders.NUM_TEMPLATES: num_templates
  }  
  for k,v in feat.items():
    if k == "batch":
      feat[k] = make_fixed_size(v, num_res)
    else:
      shape = list(v.shape)
      schema = shape_schema[k]
      assert len(shape) == len(schema), (
          f'Rank mismatch between shape and shape schema for {k}: '
          f'{shape} vs {schema}')
      pad_size = [pad_size_map.get(s2, None) or s1 for (s1, s2) in zip(shape, schema)]
      padding = [(0, p - v.shape[i]) for i, p in enumerate(pad_size)]
      feat[k] = np.pad(v, padding)
  return feat

def get_sc_pos(aa_ident, atoms_to_exclude=None):
  '''get sidechain indices/weights for all_atom14_positions'''

  # decide what atoms to exclude for each residue type
  a2e = {}
  for r in resname_to_idx:
    if isinstance(atoms_to_exclude,dict):
      a2e[r] = atoms_to_exclude.get(r,atoms_to_exclude.get("ALL",["N","C","O"]))
    else:
      a2e[r] = ["N","C","O"] if atoms_to_exclude is None else atoms_to_exclude

  # collect atom indices
  pos,pos_alt = [],[]
  N,N_non_amb = [],[]
  for n,a in enumerate(aa_ident):
    aa = idx_to_resname[a]
    atoms = set(residue_constants.residue_atoms[aa])
    atoms14 = residue_constants.restype_name_to_atom14_names[aa]
    swaps = residue_constants.residue_atom_renaming_swaps.get(aa,{})
    swaps.update({v:k for k,v in swaps.items()})
    for atom in atoms.difference(a2e[aa]):
      pos.append(n * 14 + atoms14.index(atom))
      if atom in swaps:
        pos_alt.append(n * 14 + atoms14.index(swaps[atom]))
      else:
        pos_alt.append(pos[-1])
        N_non_amb.append(n)
      N.append(n)

  pos, pos_alt = np.asarray(pos), np.asarray(pos_alt)
  non_amb = pos == pos_alt
  N, N_non_amb = np.asarray(N), np.asarray(N_non_amb)
  w = np.array([1/(n == N).sum() for n in N])
  w_na = np.array([1/(n == N_non_amb).sum() for n in N_non_amb])
  w, w_na = w/w.sum(), w_na/w_na.sum()
  return {"pos":pos, "pos_alt":pos_alt, "non_amb":non_amb,
          "weight":w, "weight_non_amb":w_na[:,None]}

def prep_input_features(L, N=1, T=1, eN=1):
  '''
  given [L]ength, [N]umber of sequences and number of [T]emplates
  return dictionary of blank features
  '''
  inputs = {'aatype': np.zeros(L,int),
            'target_feat': np.zeros((L,20)),
            'msa_feat': np.zeros((N,L,49)),
            # 23 = one_hot -> (20, UNK, GAP, MASK)
            # 1  = has deletion
            # 1  = deletion_value
            # 23 = profile
            # 1  = deletion_mean_value
  
            'seq_mask': np.ones(L),
            'msa_mask': np.ones((N,L)),
            'msa_row_mask': np.ones(N),
            'atom14_atom_exists': np.zeros((L,14)),
            'atom37_atom_exists': np.zeros((L,37)),
            'residx_atom14_to_atom37': np.zeros((L,14),int),
            'residx_atom37_to_atom14': np.zeros((L,37),int),            
            'residue_index': np.arange(L),
            'extra_deletion_value': np.zeros((eN,L)),
            'extra_has_deletion': np.zeros((eN,L)),
            'extra_msa': np.zeros((eN,L),int),
            'extra_msa_mask': np.zeros((eN,L)),
            'extra_msa_row_mask': np.zeros(eN),

            # for template inputs
            'template_aatype': np.zeros((T,L),int),
            'template_all_atom_mask': np.zeros((T,L,37)),
            'template_all_atom_positions': np.zeros((T,L,37,3)),
            'template_mask': np.zeros(T),
            'template_pseudo_beta': np.zeros((T,L,3)),
            'template_pseudo_beta_mask': np.zeros((T,L)),

            # for alphafold-multimer
            'asym_id': np.zeros(L),
            'sym_id': np.zeros(L),
            'entity_id': np.zeros(L),
            'all_atom_positions': np.zeros((N,37,3))}
  return inputs

def get_multi_id(lengths, homooligomer=False):
  '''set info for alphafold-multimer'''
  i = np.concatenate([[n]*l for n,l in enumerate(lengths)])
  if homooligomer:
    return {"asym_id":i, "sym_id":i, "entity_id":np.zeros_like(i)}
  else:
    return {"asym_id":i, "sym_id":i, "entity_id":i}