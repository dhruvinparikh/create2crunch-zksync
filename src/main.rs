use create2crunch::Config;
use std::env;
use std::process;

fn main() {
    let config = Config::new(env::args()).unwrap_or_else(|err| {
        eprintln!("Failed parsing arguments: {err}");
        eprintln!();
        eprintln!("Usage (EVM CREATE2):");
        eprintln!("  create2crunch <factory> <caller> <init_code_hash> [gpu] [leading] [total]");
        eprintln!();
        eprintln!("Usage (zkSync CREATE2):");
        eprintln!("  create2crunch --zksync <sender> <bytecode_hash> <constructor_input_hash> [gpu] [leading] [total]");
        process::exit(1);
    });

    if config.zksync {
        if config.gpu_device == 255 {
            if let Err(e) = create2crunch::cpu_zksync(config) {
                eprintln!("CPU (zkSync) application error: {e}");
                process::exit(1);
            }
        } else if let Err(e) = create2crunch::gpu_zksync(config) {
            eprintln!("GPU (zkSync) application error: {e}");
            process::exit(1);
        }
    } else {
        if config.gpu_device == 255 {
            if let Err(e) = create2crunch::cpu(config) {
                eprintln!("CPU application error: {e}");
                process::exit(1);
            }
        } else if let Err(e) = create2crunch::gpu(config) {
            eprintln!("GPU application error: {e}");
            process::exit(1);
        }
    }
}
