# Release verification

Run the test suite in an isolated Python environment. The lockfile records the
test dependencies for the distributed source. The tests use synthetic inputs.

## Commands

```bash
python -m pip install -r requirements-test.lock.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pytest -q
```

The recorded run used an explicit short temporary base directory to avoid Windows path-length limitations.
Tests generate synthetic inputs and outputs in a temporary workspace. No real data/model rerun is claimed.

## Integration tests requiring external resources

- `tests.test_dofa_checkpoint_compatibility::test_official_dofav2_checkpoint_loads_exactly_through_adapter_when_assets_are_available`: Set DOFAV2_OFFICIAL_REPO and DOFAV2_OFFICIAL_CHECKPOINT for the real compatibility test.
- `tests.test_prithvi_sen1_inference_contract::test_wrapped_cpu_model_is_moved_to_requested_cuda`: CUDA is required to verify the real wrapped-model migration contract.
- `tests.test_terramind_sen1_config::test_generated_fit_yaml_parses_with_frozen_terratorch_cli`: TerraTorch CLI integration test requires the frozen TerraTorch runtime.
- `tests.test_terramind_sen1_config::test_real_terratorch_dataset_builds_for_all_sensor_modes`: Real TerraTorch dataset construction requires TerraTorch and rasterio.
- `tests.test_terramind_sen1_config::test_real_terratorch_fast_dev_run_uses_adapted_split`: Set RSFM_RUN_TERRAMIND_GPU_INTEGRATION=1 with real Sen1 paths to run the GPU fast-dev regression.
- `tests.test_terratorch_predict_cli::test_exact_terratorch_1210_callback_and_mapping_writer_path`: Exact TerraTorch callback integration requires the frozen Colab runtime.

These skips are explicit resource prerequisites, not suppressed test failures.
Historical private evidence/presentation packages and their corresponding tests are outside this distribution.
The release includes the mathematical API, model/data contracts, preprocessing and cache identity checks,
support/validity gates, leakage tests, and input-driven paper/supplementary computations.

## Source inventory

See [the source scan](release_scan.json), [file list](../FILES.txt), and
[content manifest](../release_manifest.json). The inventory records filenames
and content hashes for the distributed source.
