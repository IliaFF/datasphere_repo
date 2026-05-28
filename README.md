# datasphere_repo

Minimal DataSphere-oriented checkout for running the JANUS + Molformer single-file pipeline.

## Included files
- `scripts/janus_molformer_singlefile.py`
- `scripts/janus_molformer_datasphere.py`
- `cluster_project/configs/datasphere_job_init_only.yaml`
- `cluster_project/configs/datasphere_job_smoke.yaml`
- `cluster_project/configs/datasphere_requirements.txt`
- `start_smiles.txt`

## Expected external project storage files
These heavy runtime files should be stored in DataSphere project storage, not in git:
- Molformer checkpoint
- QM9 JSON
- XTB binary
- shared cache JSONL
