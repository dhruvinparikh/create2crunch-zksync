#![warn(unused_crate_dependencies, unreachable_pub)]
#![deny(unused_must_use, rust_2018_idioms)]

use alloy_primitives::{hex, Address, FixedBytes};
use byteorder::{BigEndian, ByteOrder, LittleEndian};
use console::Term;
use fs4::FileExt;
use ocl::{Buffer, Context, Device, MemFlags, Platform, ProQue, Program, Queue};
use rand::{thread_rng, Rng};
use rayon::prelude::*;
use separator::Separatable;
use std::error::Error;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::prelude::*;
use std::time::{SystemTime, UNIX_EPOCH};
use terminal_size::{terminal_size, Height};
use tiny_keccak::{Hasher, Keccak};

mod reward;
pub use reward::Reward;

// workset size (tweak this!)
const WORK_SIZE: u32 = 0x4000000; // max. 0x15400000 to abs. max 0xffffffff

const WORK_FACTOR: u128 = (WORK_SIZE as u128) / 1_000_000;
const CONTROL_CHARACTER: u8 = 0xff;
const MAX_INCREMENTER: u64 = 0xffffffffffff;

static KERNEL_SRC: &str = include_str!("./kernels/keccak256.cl");
static KERNEL_SRC_ZKSYNC: &str = include_str!("./kernels/keccak256_zksync.cl");

/// Precomputed keccak256("zksyncCreate2") prefix (32 bytes)
const ZKSYNC_CREATE2_PREFIX: [u8; 32] = [
    0x20, 0x20, 0xdb, 0xa9, 0x1b, 0x30, 0xcc, 0x00, 0x06, 0x18, 0x8a, 0xf7, 0x94, 0xc2, 0xfb,
    0x30, 0xdd, 0x85, 0x20, 0xdb, 0x7e, 0x2c, 0x08, 0x8b, 0x7f, 0xc7, 0xc1, 0x03, 0xc0, 0x0c,
    0xa4, 0x94,
];

/// Requires three hex-encoded arguments: the address of the contract that will
/// be calling CREATE2, the address of the caller of said contract *(assuming
/// the contract calling CREATE2 has frontrunning protection in place - if not
/// applicable to your use-case you can set it to the null address)*, and the
/// keccak-256 hash of the bytecode that is provided by the contract calling
/// CREATE2 that will be used to initialize the new contract. An additional set
/// of three optional values may be provided: a device to target for OpenCL GPU
/// search, a threshold for leading zeroes to search for, and a threshold for
/// total zeroes to search for.
///
/// For zkSync mode (--zksync), three hex-encoded arguments are required:
/// the sender address (padded to 32 bytes), the zksolc bytecode hash, and
/// the keccak-256 hash of the ABI-encoded constructor input.
pub struct Config {
    pub factory_address: [u8; 20],
    pub calling_address: [u8; 20],
    pub init_code_hash: [u8; 32],
    pub gpu_device: u8,
    pub leading_zeroes_threshold: u8,
    pub total_zeroes_threshold: u8,
    pub zksync: bool,
    /// zkSync: sender address (20 bytes, will be left-padded to 32 in the formula)
    pub zk_sender: [u8; 20],
    /// zkSync: bytecodeHash from zksolc (32 bytes)
    pub zk_bytecode_hash: [u8; 32],
    /// zkSync: keccak256(constructorInput) (32 bytes)
    pub zk_constructor_input_hash: [u8; 32],
}

/// Validate the provided arguments and construct the Config struct.
impl Config {
    pub fn new(mut args: std::env::Args) -> Result<Self, &'static str> {
        // get args, skipping first arg (program name)
        args.next();

        // check for --zksync flag
        let first_arg = args.next().ok_or("no arguments provided")?;

        if first_arg == "--zksync" {
            return Self::new_zksync(args);
        }

        // EVM mode: first_arg is factory_address
        let factory_address_string = first_arg;
        let Some(calling_address_string) = args.next() else {
            return Err("didn't get a calling_address argument");
        };
        let Some(init_code_hash_string) = args.next() else {
            return Err("didn't get an init_code_hash argument");
        };

        let gpu_device_string = match args.next() {
            Some(arg) => arg,
            None => String::from("255"), // indicates that CPU will be used.
        };
        let leading_zeroes_threshold_string = match args.next() {
            Some(arg) => arg,
            None => String::from("3"),
        };
        let total_zeroes_threshold_string = match args.next() {
            Some(arg) => arg,
            None => String::from("5"),
        };

        // convert main arguments from hex string to vector of bytes
        let Ok(factory_address_vec) = hex::decode(factory_address_string) else {
            return Err("could not decode factory address argument");
        };
        let Ok(calling_address_vec) = hex::decode(calling_address_string) else {
            return Err("could not decode calling address argument");
        };
        let Ok(init_code_hash_vec) = hex::decode(init_code_hash_string) else {
            return Err("could not decode initialization code hash argument");
        };

        // convert from vector to fixed array
        let Ok(factory_address) = factory_address_vec.try_into() else {
            return Err("invalid length for factory address argument");
        };
        let Ok(calling_address) = calling_address_vec.try_into() else {
            return Err("invalid length for calling address argument");
        };
        let Ok(init_code_hash) = init_code_hash_vec.try_into() else {
            return Err("invalid length for initialization code hash argument");
        };

        // convert gpu arguments to u8 values
        let Ok(gpu_device) = gpu_device_string.parse::<u8>() else {
            return Err("invalid gpu device value");
        };
        let Ok(leading_zeroes_threshold) = leading_zeroes_threshold_string.parse::<u8>() else {
            return Err("invalid leading zeroes threshold value supplied");
        };
        let Ok(total_zeroes_threshold) = total_zeroes_threshold_string.parse::<u8>() else {
            return Err("invalid total zeroes threshold value supplied");
        };

        if leading_zeroes_threshold > 20 {
            return Err("invalid value for leading zeroes threshold argument. (valid: 0..=20)");
        }
        if total_zeroes_threshold > 20 && total_zeroes_threshold != 255 {
            return Err("invalid value for total zeroes threshold argument. (valid: 0..=20 | 255)");
        }

        Ok(Self {
            factory_address,
            calling_address,
            init_code_hash,
            gpu_device,
            leading_zeroes_threshold,
            total_zeroes_threshold,
            zksync: false,
            zk_sender: [0; 20],
            zk_bytecode_hash: [0; 32],
            zk_constructor_input_hash: [0; 32],
        })
    }

    fn new_zksync(mut args: std::env::Args) -> Result<Self, &'static str> {
        let Some(sender_string) = args.next() else {
            return Err("didn't get a sender argument (zkSync mode)");
        };
        let Some(bytecode_hash_string) = args.next() else {
            return Err("didn't get a bytecode_hash argument (zkSync mode)");
        };
        let Some(constructor_input_hash_string) = args.next() else {
            return Err("didn't get a constructor_input_hash argument (zkSync mode)");
        };

        let gpu_device_string = match args.next() {
            Some(arg) => arg,
            None => String::from("255"),
        };
        let leading_zeroes_threshold_string = match args.next() {
            Some(arg) => arg,
            None => String::from("3"),
        };
        let total_zeroes_threshold_string = match args.next() {
            Some(arg) => arg,
            None => String::from("5"),
        };

        let Ok(sender_vec) = hex::decode(sender_string) else {
            return Err("could not decode sender address argument");
        };
        let Ok(bytecode_hash_vec) = hex::decode(bytecode_hash_string) else {
            return Err("could not decode bytecode hash argument");
        };
        let Ok(constructor_input_hash_vec) = hex::decode(constructor_input_hash_string) else {
            return Err("could not decode constructor input hash argument");
        };

        let Ok(zk_sender) = sender_vec.try_into() else {
            return Err("invalid length for sender address (expected 20 bytes)");
        };
        let Ok(zk_bytecode_hash): Result<[u8; 32], _> = bytecode_hash_vec.try_into() else {
            return Err("invalid length for bytecode hash (expected 32 bytes)");
        };
        let Ok(zk_constructor_input_hash): Result<[u8; 32], _> =
            constructor_input_hash_vec.try_into()
        else {
            return Err("invalid length for constructor input hash (expected 32 bytes)");
        };

        let Ok(gpu_device) = gpu_device_string.parse::<u8>() else {
            return Err("invalid gpu device value");
        };
        let Ok(leading_zeroes_threshold) = leading_zeroes_threshold_string.parse::<u8>() else {
            return Err("invalid leading zeroes threshold value supplied");
        };
        let Ok(total_zeroes_threshold) = total_zeroes_threshold_string.parse::<u8>() else {
            return Err("invalid total zeroes threshold value supplied");
        };

        if leading_zeroes_threshold > 20 {
            return Err("invalid value for leading zeroes threshold argument. (valid: 0..=20)");
        }
        if total_zeroes_threshold > 20 && total_zeroes_threshold != 255 {
            return Err("invalid value for total zeroes threshold argument. (valid: 0..=20 | 255)");
        }

        Ok(Self {
            factory_address: [0; 20],
            calling_address: [0; 20],
            init_code_hash: [0; 32],
            gpu_device,
            leading_zeroes_threshold,
            total_zeroes_threshold,
            zksync: true,
            zk_sender,
            zk_bytecode_hash,
            zk_constructor_input_hash,
        })
    }
}

/// Given a Config object with a factory address, a caller address, and a
/// keccak-256 hash of the contract initialization code, search for salts that
/// will enable the factory contract to deploy a contract to a gas-efficient
/// address via CREATE2.
///
/// The 32-byte salt is constructed as follows:
///   - the 20-byte calling address (to prevent frontrunning)
///   - a random 6-byte segment (to prevent collisions with other runs)
///   - a 6-byte nonce segment (incrementally stepped through during the run)
///
/// When a salt that will result in the creation of a gas-efficient contract
/// address is found, it will be appended to `efficient_addresses.txt` along
/// with the resultant address and the "value" (i.e. approximate rarity) of the
/// resultant address.
pub fn cpu(config: Config) -> Result<(), Box<dyn Error>> {
    // (create if necessary) and open a file where found salts will be written
    let file = output_file();

    // create object for computing rewards (relative rarity) for a given address
    let rewards = Reward::new();

    // begin searching for addresses
    loop {
        // header: 0xff ++ factory ++ caller ++ salt_random_segment (47 bytes)
        let mut header = [0; 47];
        header[0] = CONTROL_CHARACTER;
        header[1..21].copy_from_slice(&config.factory_address);
        header[21..41].copy_from_slice(&config.calling_address);
        header[41..].copy_from_slice(&FixedBytes::<6>::random()[..]);

        // create new hash object
        let mut hash_header = Keccak::v256();

        // update hash with header
        hash_header.update(&header);

        // iterate over a 6-byte nonce and compute each address
        (0..MAX_INCREMENTER)
            .into_par_iter() // parallelization
            .for_each(|salt| {
                let salt = salt.to_le_bytes();
                let salt_incremented_segment = &salt[..6];

                // clone the partially-hashed object
                let mut hash = hash_header.clone();

                // update with body and footer (total: 38 bytes)
                hash.update(salt_incremented_segment);
                hash.update(&config.init_code_hash);

                // hash the payload and get the result
                let mut res: [u8; 32] = [0; 32];
                hash.finalize(&mut res);

                // get the address that results from the hash
                let address = <&Address>::try_from(&res[12..]).unwrap();

                // count total and leading zero bytes
                let mut total = 0;
                let mut leading = 21;
                for (i, &b) in address.iter().enumerate() {
                    if b == 0 {
                        total += 1;
                    } else if leading == 21 {
                        // set leading on finding non-zero byte
                        leading = i;
                    }
                }

                // only proceed if there are at least three zero bytes
                if total < 3 {
                    return;
                }

                // look up the reward amount
                let key = leading * 20 + total;
                let reward_amount = rewards.get(&key);

                // only proceed if an efficient address has been found
                if reward_amount.is_none() {
                    return;
                }

                // get the full salt used to create the address
                let header_hex_string = hex::encode(header);
                let body_hex_string = hex::encode(salt_incremented_segment);
                let full_salt = format!("0x{}{}", &header_hex_string[42..], &body_hex_string);

                // display the salt and the address.
                let output = format!(
                    "{full_salt} => {address} => {}",
                    reward_amount.unwrap_or("0")
                );
                println!("{output}");

                // create a lock on the file before writing
                file.lock_exclusive().expect("Couldn't lock file.");

                // write the result to file
                writeln!(&file, "{output}")
                    .expect("Couldn't write to `efficient_addresses.txt` file.");

                // release the file lock
                file.unlock().expect("Couldn't unlock file.")
            });
    }
}

/// Given a Config object with a factory address, a caller address, a keccak-256
/// hash of the contract initialization code, and a device ID, search for salts
/// using OpenCL that will enable the factory contract to deploy a contract to a
/// gas-efficient address via CREATE2. This method also takes threshold values
/// for both leading zero bytes and total zero bytes - any address that does not
/// meet or exceed the threshold will not be returned. Default threshold values
/// are three leading zeroes or five total zeroes.
///
/// The 32-byte salt is constructed as follows:
///   - the 20-byte calling address (to prevent frontrunning)
///   - a random 4-byte segment (to prevent collisions with other runs)
///   - a 4-byte segment unique to each work group running in parallel
///   - a 4-byte nonce segment (incrementally stepped through during the run)
///
/// When a salt that will result in the creation of a gas-efficient contract
/// address is found, it will be appended to `efficient_addresses.txt` along
/// with the resultant address and the "value" (i.e. approximate rarity) of the
/// resultant address.
///
/// This method is still highly experimental and could almost certainly use
/// further optimization - contributions are more than welcome!
pub fn gpu(config: Config) -> ocl::Result<()> {
    println!(
        "Setting up experimental OpenCL miner using device {}...",
        config.gpu_device
    );

    // (create if necessary) and open a file where found salts will be written
    let file = output_file();

    // create object for computing rewards (relative rarity) for a given address
    let rewards = Reward::new();

    // track how many addresses have been found and information about them
    let mut found: u64 = 0;
    let mut found_list: Vec<String> = vec![];

    // set up a controller for terminal output
    let term = Term::stdout();

    // set up a platform to use
    let platform = Platform::new(ocl::core::default_platform()?);

    // set up the device to use
    let device = Device::by_idx_wrap(platform, config.gpu_device as usize)?;

    // set up the context to use
    let context = Context::builder()
        .platform(platform)
        .devices(device)
        .build()?;

    // set up the program to use
    let program = Program::builder()
        .devices(device)
        .src(mk_kernel_src(&config))
        .build(&context)?;

    // set up the queue to use
    let queue = Queue::new(&context, device, None)?;

    // set up the "proqueue" (or amalgamation of various elements) to use
    let ocl_pq = ProQue::new(context, queue, program, Some(WORK_SIZE));

    // create a random number generator
    let mut rng = thread_rng();

    // determine the start time
    let start_time: f64 = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();

    // set up variables for tracking performance
    let mut rate: f64 = 0.0;
    let mut cumulative_nonce: u64 = 0;

    // the previous timestamp of printing to the terminal
    let mut previous_time: f64 = 0.0;

    // the last work duration in milliseconds
    let mut work_duration_millis: u64 = 0;

    // begin searching for addresses
    loop {
        // construct the 4-byte message to hash, leaving last 8 of salt empty
        let salt = FixedBytes::<4>::random();

        // build a corresponding buffer for passing the message to the kernel
        let message_buffer = Buffer::builder()
            .queue(ocl_pq.queue().clone())
            .flags(MemFlags::new().read_only())
            .len(4)
            .copy_host_slice(&salt[..])
            .build()?;

        // reset nonce & create a buffer to view it in little-endian
        // for more uniformly distributed nonces, we shall initialize it to a random value
        let mut nonce: [u32; 1] = rng.gen();
        let mut view_buf = [0; 8];

        // build a corresponding buffer for passing the nonce to the kernel
        let mut nonce_buffer = Buffer::builder()
            .queue(ocl_pq.queue().clone())
            .flags(MemFlags::new().read_only())
            .len(1)
            .copy_host_slice(&nonce)
            .build()?;

        // establish a buffer for nonces that result in desired addresses
        let mut solutions: Vec<u64> = vec![0; 1];
        let solutions_buffer = Buffer::builder()
            .queue(ocl_pq.queue().clone())
            .flags(MemFlags::new().write_only())
            .len(1)
            .copy_host_slice(&solutions)
            .build()?;

        // repeatedly enqueue kernel to search for new addresses
        loop {
            // build the kernel and define the type of each buffer
            let kern = ocl_pq
                .kernel_builder("hashMessage")
                .arg_named("message", None::<&Buffer<u8>>)
                .arg_named("nonce", None::<&Buffer<u32>>)
                .arg_named("solutions", None::<&Buffer<u64>>)
                .build()?;

            // set each buffer
            kern.set_arg("message", Some(&message_buffer))?;
            kern.set_arg("nonce", Some(&nonce_buffer))?;
            kern.set_arg("solutions", &solutions_buffer)?;

            // enqueue the kernel
            unsafe { kern.enq()? };

            // calculate the current time
            let mut now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            let current_time = now.as_secs() as f64;

            // we don't want to print too fast
            let print_output = current_time - previous_time > 0.99;
            previous_time = current_time;

            // clear the terminal screen
            if print_output {
                term.clear_screen()?;

                // get the total runtime and parse into hours : minutes : seconds
                let total_runtime = current_time - start_time;
                let total_runtime_hrs = total_runtime as u64 / 3600;
                let total_runtime_mins = (total_runtime as u64 - total_runtime_hrs * 3600) / 60;
                let total_runtime_secs = total_runtime
                    - (total_runtime_hrs * 3600) as f64
                    - (total_runtime_mins * 60) as f64;

                // determine the number of attempts being made per second
                let work_rate: u128 = WORK_FACTOR * cumulative_nonce as u128;
                if total_runtime > 0.0 {
                    rate = 1.0 / total_runtime;
                }

                // fill the buffer for viewing the properly-formatted nonce
                LittleEndian::write_u64(&mut view_buf, (nonce[0] as u64) << 32);

                // calculate the terminal height, defaulting to a height of ten rows
                let height = terminal_size().map(|(_w, Height(h))| h).unwrap_or(10);

                // display information about the total runtime and work size
                term.write_line(&format!(
                    "total runtime: {}:{:02}:{:02} ({} cycles)\t\t\t\
                     work size per cycle: {}",
                    total_runtime_hrs,
                    total_runtime_mins,
                    total_runtime_secs,
                    cumulative_nonce,
                    WORK_SIZE.separated_string(),
                ))?;

                // display information about the attempt rate and found solutions
                term.write_line(&format!(
                    "rate: {:.2} million attempts per second\t\t\t\
                     total found this run: {}",
                    work_rate as f64 * rate,
                    found
                ))?;

                // display information about the current search criteria
                term.write_line(&format!(
                    "current search space: {}xxxxxxxx{:08x}\t\t\
                     threshold: {} leading or {} total zeroes",
                    hex::encode(salt),
                    BigEndian::read_u64(&view_buf),
                    config.leading_zeroes_threshold,
                    config.total_zeroes_threshold
                ))?;

                // display recently found solutions based on terminal height
                let rows = if height < 5 { 1 } else { height as usize - 4 };
                let last_rows: Vec<String> = found_list.iter().cloned().rev().take(rows).collect();
                let ordered: Vec<String> = last_rows.iter().cloned().rev().collect();
                let recently_found = &ordered.join("\n");
                term.write_line(recently_found)?;
            }

            // increment the cumulative nonce (does not reset after a match)
            cumulative_nonce += 1;

            // record the start time of the work
            let work_start_time_millis = now.as_secs() * 1000 + now.subsec_nanos() as u64 / 1000000;

            // sleep for 98% of the previous work duration to conserve CPU
            if work_duration_millis != 0 {
                std::thread::sleep(std::time::Duration::from_millis(
                    work_duration_millis * 980 / 1000,
                ));
            }

            // read the solutions from the device
            solutions_buffer.read(&mut solutions).enq()?;

            // record the end time of the work and compute how long the work took
            now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            work_duration_millis = (now.as_secs() * 1000 + now.subsec_nanos() as u64 / 1000000)
                - work_start_time_millis;

            // if at least one solution is found, end the loop
            if solutions[0] != 0 {
                break;
            }

            // if no solution has yet been found, increment the nonce
            nonce[0] += 1;

            // update the nonce buffer with the incremented nonce value
            nonce_buffer = Buffer::builder()
                .queue(ocl_pq.queue().clone())
                .flags(MemFlags::new().read_write())
                .len(1)
                .copy_host_slice(&nonce)
                .build()?;
        }

        // iterate over each solution, first converting to a fixed array
        for &solution in &solutions {
            if solution == 0 {
                continue;
            }

            let solution = solution.to_le_bytes();

            let mut solution_message = [0; 85];
            solution_message[0] = CONTROL_CHARACTER;
            solution_message[1..21].copy_from_slice(&config.factory_address);
            solution_message[21..41].copy_from_slice(&config.calling_address);
            solution_message[41..45].copy_from_slice(&salt[..]);
            solution_message[45..53].copy_from_slice(&solution);
            solution_message[53..].copy_from_slice(&config.init_code_hash);

            // create new hash object
            let mut hash = Keccak::v256();

            // update with header
            hash.update(&solution_message);

            // hash the payload and get the result
            let mut res: [u8; 32] = [0; 32];
            hash.finalize(&mut res);

            // get the address that results from the hash
            let address = <&Address>::try_from(&res[12..]).unwrap();

            // count total and leading zero bytes
            let mut total = 0;
            let mut leading = 0;
            for (i, &b) in address.iter().enumerate() {
                if b == 0 {
                    total += 1;
                } else if leading == 0 {
                    // set leading on finding non-zero byte
                    leading = i;
                }
            }

            let key = leading * 20 + total;
            let reward = rewards.get(&key).unwrap_or("0");
            let output = format!(
                "0x{}{}{} => {} => {}",
                hex::encode(config.calling_address),
                hex::encode(salt),
                hex::encode(solution),
                address,
                reward,
            );

            let show = format!("{output} ({leading} / {total})");
            found_list.push(show.to_string());

            file.lock_exclusive().expect("Couldn't lock file.");

            writeln!(&file, "{output}").expect("Couldn't write to `efficient_addresses.txt` file.");

            file.unlock().expect("Couldn't unlock file.");
            found += 1;
        }
    }
}

/// zkSync CREATE2 CPU miner.
///
/// The 160-byte preimage:
///   prefix(32) + sender_padded(32) + salt(32) + bytecodeHash(32) + constructorInputHash(32)
///
/// Salt structure: 26 random bytes + 6 nonce bytes = 32 bytes
pub fn cpu_zksync(config: Config) -> Result<(), Box<dyn Error>> {
    let file = output_file();
    let rewards = Reward::new();

    // sender left-padded to 32 bytes (12 zero bytes + 20 address bytes)
    let mut sender_padded = [0u8; 32];
    sender_padded[12..].copy_from_slice(&config.zk_sender);

    loop {
        // header: prefix(32) + sender_padded(32) + salt_random(26) = 90 bytes
        let mut header = [0u8; 90];
        header[0..32].copy_from_slice(&ZKSYNC_CREATE2_PREFIX);
        header[32..64].copy_from_slice(&sender_padded);
        header[64..90].copy_from_slice(&FixedBytes::<26>::random()[..]);

        // pre-hash the static + random portion
        let mut hash_header = Keccak::v256();
        hash_header.update(&header);

        // iterate over a 6-byte nonce and compute each address
        (0..MAX_INCREMENTER)
            .into_par_iter()
            .for_each(|nonce| {
                let nonce_bytes = nonce.to_le_bytes();
                let nonce_segment = &nonce_bytes[..6];

                let mut hash = hash_header.clone();
                hash.update(nonce_segment);
                hash.update(&config.zk_bytecode_hash);
                hash.update(&config.zk_constructor_input_hash);

                let mut res: [u8; 32] = [0; 32];
                hash.finalize(&mut res);

                // get the address (last 20 bytes of hash)
                let address = <&Address>::try_from(&res[12..]).unwrap();

                // count total and leading zero bytes
                let mut total = 0;
                let mut leading = 21;
                for (i, &b) in address.iter().enumerate() {
                    if b == 0 {
                        total += 1;
                    } else if leading == 21 {
                        leading = i;
                    }
                }

                if total < 3 {
                    return;
                }

                let key = leading * 20 + total;
                let reward_amount = rewards.get(&key);
                if reward_amount.is_none() {
                    return;
                }

                // full 32-byte salt: 26 random + 6 nonce
                let full_salt = format!(
                    "0x{}{}",
                    hex::encode(&header[64..90]),
                    hex::encode(nonce_segment)
                );

                let output = format!(
                    "{full_salt} => {address} => {}",
                    reward_amount.unwrap_or("0")
                );
                println!("{output}");

                file.lock_exclusive().expect("Couldn't lock file.");
                writeln!(&file, "{output}")
                    .expect("Couldn't write to `efficient_addresses.txt` file.");
                file.unlock().expect("Couldn't unlock file.");
            });
    }
}

/// zkSync CREATE2 GPU miner using OpenCL.
///
/// The 160-byte preimage:
///   prefix(32) + sender_padded(32) + salt(32) + bytecodeHash(32) + constructorInputHash(32)
///
/// Salt structure for GPU: 24 random bytes + 4 global_id + 4 nonce = 32 bytes
pub fn gpu_zksync(config: Config) -> ocl::Result<()> {
    println!(
        "Setting up experimental OpenCL miner (zkSync mode) using device {}...",
        config.gpu_device
    );

    let file = output_file();
    let rewards = Reward::new();

    let mut found: u64 = 0;
    let mut found_list: Vec<String> = vec![];

    let term = Term::stdout();

    let platform = Platform::new(ocl::core::default_platform()?);
    let device = Device::by_idx_wrap(platform, config.gpu_device as usize)?;
    let context = Context::builder()
        .platform(platform)
        .devices(device)
        .build()?;

    let program = Program::builder()
        .devices(device)
        .src(mk_kernel_src_zksync(&config))
        .build(&context)?;

    let queue = Queue::new(&context, device, None)?;
    let ocl_pq = ProQue::new(context, queue, program, Some(WORK_SIZE));

    let mut rng = thread_rng();

    let start_time: f64 = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();

    let mut rate: f64 = 0.0;
    let mut cumulative_nonce: u64 = 0;
    let mut previous_time: f64 = 0.0;
    let mut work_duration_millis: u64 = 0;

    loop {
        // 24 random bytes for the salt
        let salt = FixedBytes::<24>::random();

        let message_buffer = Buffer::builder()
            .queue(ocl_pq.queue().clone())
            .flags(MemFlags::new().read_only())
            .len(24)
            .copy_host_slice(&salt[..])
            .build()?;

        let mut nonce: [u32; 1] = rng.gen();
        let mut view_buf = [0; 8];

        let mut nonce_buffer = Buffer::builder()
            .queue(ocl_pq.queue().clone())
            .flags(MemFlags::new().read_only())
            .len(1)
            .copy_host_slice(&nonce)
            .build()?;

        let mut solutions: Vec<u64> = vec![0; 1];
        let solutions_buffer = Buffer::builder()
            .queue(ocl_pq.queue().clone())
            .flags(MemFlags::new().write_only())
            .len(1)
            .copy_host_slice(&solutions)
            .build()?;

        loop {
            let kern = ocl_pq
                .kernel_builder("hashMessage")
                .arg_named("message", None::<&Buffer<u8>>)
                .arg_named("nonce", None::<&Buffer<u32>>)
                .arg_named("solutions", None::<&Buffer<u64>>)
                .build()?;

            kern.set_arg("message", Some(&message_buffer))?;
            kern.set_arg("nonce", Some(&nonce_buffer))?;
            kern.set_arg("solutions", &solutions_buffer)?;

            unsafe { kern.enq()? };

            let mut now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            let current_time = now.as_secs() as f64;
            let print_output = current_time - previous_time > 0.99;
            previous_time = current_time;

            if print_output {
                term.clear_screen()?;

                let total_runtime = current_time - start_time;
                let total_runtime_hrs = total_runtime as u64 / 3600;
                let total_runtime_mins = (total_runtime as u64 - total_runtime_hrs * 3600) / 60;
                let total_runtime_secs = total_runtime
                    - (total_runtime_hrs * 3600) as f64
                    - (total_runtime_mins * 60) as f64;

                let work_rate: u128 = WORK_FACTOR * cumulative_nonce as u128;
                if total_runtime > 0.0 {
                    rate = 1.0 / total_runtime;
                }

                LittleEndian::write_u64(&mut view_buf, (nonce[0] as u64) << 32);

                let height = terminal_size().map(|(_w, Height(h))| h).unwrap_or(10);

                term.write_line(&format!(
                    "total runtime: {}:{:02}:{:02} ({} cycles)\t\t\t\
                     work size per cycle: {} [zkSync mode]",
                    total_runtime_hrs,
                    total_runtime_mins,
                    total_runtime_secs,
                    cumulative_nonce,
                    WORK_SIZE.separated_string(),
                ))?;

                term.write_line(&format!(
                    "rate: {:.2} million attempts per second\t\t\t\
                     total found this run: {}",
                    work_rate as f64 * rate,
                    found
                ))?;

                term.write_line(&format!(
                    "current search space: {}xxxxxxxx{:08x}\t\t\
                     threshold: {} leading or {} total zeroes",
                    hex::encode(salt),
                    BigEndian::read_u64(&view_buf),
                    config.leading_zeroes_threshold,
                    config.total_zeroes_threshold
                ))?;

                let rows = if height < 5 { 1 } else { height as usize - 4 };
                let last_rows: Vec<String> = found_list.iter().cloned().rev().take(rows).collect();
                let ordered: Vec<String> = last_rows.iter().cloned().rev().collect();
                let recently_found = &ordered.join("\n");
                term.write_line(recently_found)?;
            }

            cumulative_nonce += 1;

            let work_start_time_millis =
                now.as_secs() * 1000 + now.subsec_nanos() as u64 / 1000000;

            if work_duration_millis != 0 {
                std::thread::sleep(std::time::Duration::from_millis(
                    work_duration_millis * 980 / 1000,
                ));
            }

            solutions_buffer.read(&mut solutions).enq()?;

            now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
            work_duration_millis = (now.as_secs() * 1000 + now.subsec_nanos() as u64 / 1000000)
                - work_start_time_millis;

            if solutions[0] != 0 {
                break;
            }

            nonce[0] += 1;

            nonce_buffer = Buffer::builder()
                .queue(ocl_pq.queue().clone())
                .flags(MemFlags::new().read_write())
                .len(1)
                .copy_host_slice(&nonce)
                .build()?;
        }

        // verify and output each solution
        for &solution in &solutions {
            if solution == 0 {
                continue;
            }

            let solution = solution.to_le_bytes();

            // reconstruct 160-byte message
            let mut msg = [0u8; 160];
            msg[0..32].copy_from_slice(&ZKSYNC_CREATE2_PREFIX);
            // sender padded (12 zero bytes already in msg, then 20 address bytes)
            msg[44..64].copy_from_slice(&config.zk_sender);
            // salt: 24 random + 8 solution
            msg[64..88].copy_from_slice(&salt[..]);
            msg[88..96].copy_from_slice(&solution);
            msg[96..128].copy_from_slice(&config.zk_bytecode_hash);
            msg[128..160].copy_from_slice(&config.zk_constructor_input_hash);

            let mut hash = Keccak::v256();
            hash.update(&msg);
            let mut res: [u8; 32] = [0; 32];
            hash.finalize(&mut res);

            let address = <&Address>::try_from(&res[12..]).unwrap();

            let mut total = 0;
            let mut leading = 0;
            for (i, &b) in address.iter().enumerate() {
                if b == 0 {
                    total += 1;
                } else if leading == 0 {
                    leading = i;
                }
            }

            let key = leading * 20 + total;
            let reward = rewards.get(&key).unwrap_or("0");

            // full 32-byte salt = 24 random + 8 solution nonce
            let output = format!(
                "0x{}{} => {} => {}",
                hex::encode(salt),
                hex::encode(solution),
                address,
                reward,
            );

            let show = format!("{output} ({leading} / {total})");
            found_list.push(show.to_string());

            file.lock_exclusive().expect("Couldn't lock file.");
            writeln!(&file, "{output}")
                .expect("Couldn't write to `efficient_addresses.txt` file.");
            file.unlock().expect("Couldn't unlock file.");
            found += 1;
        }
    }
}

#[track_caller]
fn output_file() -> File {
    OpenOptions::new()
        .append(true)
        .create(true)
        .read(true)
        .open("efficient_addresses.txt")
        .expect("Could not create or open `efficient_addresses.txt` file.")
}

/// Creates the OpenCL kernel source code by populating the template with the
/// values from the Config object.
fn mk_kernel_src(config: &Config) -> String {
    let mut src = String::with_capacity(2048 + KERNEL_SRC.len());

    let factory = config.factory_address.iter();
    let caller = config.calling_address.iter();
    let hash = config.init_code_hash.iter();
    let hash = hash.enumerate().map(|(i, x)| (i + 52, x));
    for (i, x) in factory.chain(caller).enumerate().chain(hash) {
        writeln!(src, "#define S_{} {}u", i + 1, x).unwrap();
    }
    let lz = config.leading_zeroes_threshold;
    writeln!(src, "#define LEADING_ZEROES {lz}").unwrap();
    let tz = config.total_zeroes_threshold;
    writeln!(src, "#define TOTAL_ZEROES {tz}").unwrap();

    src.push_str(KERNEL_SRC);

    src
}

/// Creates the OpenCL kernel source code for zkSync CREATE2 mode.
/// Defines S_1..S_64 (prefix + sender), S_97..S_128 (bytecodeHash),
/// and S_129..S_160 (constructorInputHash). S_65..S_96 (salt) are variable.
fn mk_kernel_src_zksync(config: &Config) -> String {
    let mut src = String::with_capacity(4096 + KERNEL_SRC_ZKSYNC.len());

    // sender left-padded to 32 bytes
    let mut sender_padded = [0u8; 32];
    sender_padded[12..].copy_from_slice(&config.zk_sender);

    // S_1..S_32: ZKSYNC_CREATE2_PREFIX (bytes 0-31)
    for (i, &b) in ZKSYNC_CREATE2_PREFIX.iter().enumerate() {
        writeln!(src, "#define S_{} {}u", i + 1, b).unwrap();
    }

    // S_33..S_64: sender_padded (bytes 32-63)
    for (i, &b) in sender_padded.iter().enumerate() {
        writeln!(src, "#define S_{} {}u", i + 33, b).unwrap();
    }

    // S_65..S_96 are the salt (variable, not defined)

    // S_97..S_128: bytecodeHash (bytes 96-127)
    for (i, &b) in config.zk_bytecode_hash.iter().enumerate() {
        writeln!(src, "#define S_{} {}u", i + 97, b).unwrap();
    }

    // S_129..S_160: constructorInputHash (bytes 128-159)
    for (i, &b) in config.zk_constructor_input_hash.iter().enumerate() {
        writeln!(src, "#define S_{} {}u", i + 129, b).unwrap();
    }

    let lz = config.leading_zeroes_threshold;
    writeln!(src, "#define LEADING_ZEROES {lz}").unwrap();
    let tz = config.total_zeroes_threshold;
    writeln!(src, "#define TOTAL_ZEROES {tz}").unwrap();

    src.push_str(KERNEL_SRC_ZKSYNC);

    src
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiny_keccak::{Hasher, Keccak};

    #[test]
    fn verify_zksync_prefix_constant() {
        let mut hasher = Keccak::v256();
        hasher.update(b"zksyncCreate2");
        let mut prefix = [0u8; 32];
        hasher.finalize(&mut prefix);
        assert_eq!(prefix, ZKSYNC_CREATE2_PREFIX, "ZKSYNC_CREATE2_PREFIX constant is incorrect");
    }

    #[test]
    fn verify_mined_address() {
        let sender = hex::decode("0000000000000000000000000000000000010000").unwrap();
        let salt = hex::decode("5885f89bacc5267b6e583f0021ec8eb6fc6a9f8aca6405a14269a36937000004").unwrap();
        let bytecode_hash = hex::decode("0100002de2a4f8ad388054a581dd38d04f8caa0cc1647034494351fecb597e06").unwrap();
        let constructor_input_hash = hex::decode("c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470").unwrap();

        let mut msg = Vec::with_capacity(160);
        msg.extend_from_slice(&ZKSYNC_CREATE2_PREFIX);
        msg.extend_from_slice(&[0u8; 12]); // left-pad sender
        msg.extend_from_slice(&sender);
        msg.extend_from_slice(&salt);
        msg.extend_from_slice(&bytecode_hash);
        msg.extend_from_slice(&constructor_input_hash);
        assert_eq!(msg.len(), 160);

        let mut hasher = Keccak::v256();
        hasher.update(&msg);
        let mut res = [0u8; 32];
        hasher.finalize(&mut res);

        let address = &res[12..32];
        let expected = hex::decode("00000043650d847f7f7c7c9974ca2d532e5addeb").unwrap();
        assert_eq!(address, expected.as_slice(), "Mined address does not match expected!");
    }

    /// Helper to verify a zkSync CREATE2 address
    fn verify_zksync_address(sender_hex: &str, salt_hex: &str, bytecode_hash_hex: &str, constructor_input_hash_hex: &str, expected_addr_hex: &str) {
        let sender = hex::decode(sender_hex).unwrap();
        let salt = hex::decode(salt_hex).unwrap();
        let bytecode_hash = hex::decode(bytecode_hash_hex).unwrap();
        let constructor_input_hash = hex::decode(constructor_input_hash_hex).unwrap();

        let mut msg = Vec::with_capacity(160);
        msg.extend_from_slice(&ZKSYNC_CREATE2_PREFIX);
        msg.extend_from_slice(&[0u8; 12]);
        msg.extend_from_slice(&sender);
        msg.extend_from_slice(&salt);
        msg.extend_from_slice(&bytecode_hash);
        msg.extend_from_slice(&constructor_input_hash);
        assert_eq!(msg.len(), 160);

        let mut hasher = Keccak::v256();
        hasher.update(&msg);
        let mut res = [0u8; 32];
        hasher.finalize(&mut res);

        let address = &res[12..32];
        let expected = hex::decode(expected_addr_hex).unwrap();
        assert_eq!(address, expected.as_slice(), "Address mismatch!");
    }

    #[test]
    fn verify_hopv2_implementation() {
        verify_zksync_address(
            "0000000000000000000000000000000000010000",
            "070c0543fb5ab610f6ecdaaae669b426a7e12436fecbfec15b6963bf54000010",
            "0100075b76ae9ac5481afa04f066daeb43f25b709358040665df9acce858942a",
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
            "00000001Fc41bB036e7e894F70879F7cA8a4adFc",
        );
    }

    #[test]
    fn verify_hopv2_proxy() {
        verify_zksync_address(
            "0000000000000000000000000000000000010000",
            "53a08a10d007da760c7dfc6c9b327cb1a5d871f9cd0dc1d98091831072010008",
            "010000cfc5ec4899fe1afb5ee91e52433aa1089de03eb4fbe3dbb67dc1a6f55a",
            "bc82984f42f0621d26c4816c739d696bf7eac32390f8a0c8998837fa0c7eb6ea",
            "0000000175B6B4DDe153c7aE06E4F0b27eEe42DF",
        );
    }

    #[test]
    fn verify_hopv2_remote_admin() {
        verify_zksync_address(
            "0000000000000000000000000000000000010000",
            "de7132b04e420f266d0dd26cb34b7b4e2540d5fe9a55b55620fce04cdc018021",
            "0100008bc5b4435f4bf1420fec25c30c5d5a001616032a936e255af46b1a2fd8",
            "61aa4b87986ffe87b689d8db48cf9973e2eddba9289a68a6732afe30f75b654b",
            "0000000221a0682d34a635ecAa38C98b31EfFc51",
        );
    }
}
