Code coming from https://github.com/mk-minchul/dcface alignment stage.
See uv_env_toml folder for packages installation

Simple Utilisation : 
```bash
python main.py --root <input_folder> \
               --save_root <output_folder> --ignore_failed
```

Multi-Process alignment:
```bash
python main.py --root <input_folder> \
               --save_root <output_folder> --ignore_failed \
               --partition_idx <PID> --num_partition <NumberOfProcesses>
```
