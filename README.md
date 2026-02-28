# create2crunch

> A Rust program for finding salts that create gas-efficient Ethereum addresses via CREATE2. Supports both **standard EVM** and **zkSync ERA / zkEVM** CREATE2 formulas.

Forked from [0age/create2crunch](https://github.com/0age/create2crunch) with added zkSync support.

## Standard EVM CREATE2

Provide three arguments: a factory address (or contract that will call CREATE2), a caller address (for factory addresses that require it as a protection against frontrunning), and the keccak-256 hash of the initialization code of the contract that the factory will deploy.

```
address = keccak256(0xff ++ factory ++ salt ++ keccak256(init_code))[12:]
```

```sh
$ export FACTORY="0x0000000000ffe8b47b3e2130213b802212439497"
$ export CALLER="<YOUR_DEPLOYER_ADDRESS_OF_CHOICE_GOES_HERE>"
$ export INIT_CODE_HASH="<HASH_OF_YOUR_CONTRACT_INIT_CODE_GOES_HERE>"
$ cargo run --release $FACTORY $CALLER $INIT_CODE_HASH
```

Live `Create2Factory` contracts can be found [here](https://blockscan.com/address/0x0000000000ffe8b47b3e2130213b802212439497).

### GPU (OpenCL)

Include a fourth parameter specifying the GPU device ID, and optionally a fifth and sixth parameter to filter by leading zero bytes and total zero bytes thresholds:

```sh
$ cargo run --release $FACTORY $CALLER $INIT_CODE_HASH 2 4 6
```

You may want to tweak the `WORK_SIZE` parameter in `src/lib.rs`.

## zkSync CREATE2

zkSync ERA (and zkEVM chains like Abstract) uses a different CREATE2 formula. The address is derived from a 160-byte input:

```
address = keccak256(
    keccak256("zksyncCreate2")  // 32-byte prefix
    ++ pad32(sender)             // 32-byte sender (always 0x0000...10000 = L2_CREATE2_FACTORY)
    ++ salt                      // 32-byte salt
    ++ bytecodeHash              // 32-byte zksolc bytecode hash
    ++ keccak256(constructorInput) // 32-byte hash of abi-encoded constructor args
)[12:]
```

### Usage

```sh
$ export SENDER="0x0000000000000000000000000000000000010000"
$ export BYTECODE_HASH="<ZKSOLC_BYTECODE_HASH>"
$ export CONSTRUCTOR_INPUT_HASH="<KECCAK256_OF_ABI_ENCODED_CONSTRUCTOR_ARGS>"
$ cargo run --release -- --zksync $SENDER $BYTECODE_HASH $CONSTRUCTOR_INPUT_HASH
```

For contracts with no constructor arguments, use the keccak256 of empty bytes:
```sh
$ export CONSTRUCTOR_INPUT_HASH="0xc5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
```

### GPU (OpenCL)

```sh
$ cargo run --release -- --zksync $SENDER $BYTECODE_HASH $CONSTRUCTOR_INPUT_HASH 2 4 6
```

### Getting bytecodeHash from zksolc

The `bytecodeHash` is **not** `keccak256(init_code)`. It is the zksolc-specific bytecode hash found in the compiler output:

```sh
# Using foundry-zksync
$ forge build --zksync
$ cat zkout/MyContract.sol/MyContract.json | jq -r '.hash'
```

### Getting constructorInputHash

```sh
# For constructor(address _a, address _b, address _c):
$ cast abi-encode "constructor(address,address,address)" 0xAddr1 0xAddr2 0xAddr3 | cast keccak256
```

## Output

For each efficient address found, the salt, resultant address, and value *(i.e. approximate rarity)* will be written to `efficient_addresses.txt`. Verify that one of the salts actually results in the intended address before getting in too deep. Be sure not to change the factory address or the init code without first removing any existing data to prevent the two salt types from becoming commingled.

There's also a *very* simple monitoring tool available if you run `$ python3 analysis.py` in another tab.

## Testing

```sh
$ cargo test
```

The test suite includes verification of:
- zkSync CREATE2 prefix constant
- Known contract address derivations against on-chain values

## Credits

Originally built by [0age](https://github.com/0age) for use with [`Pr000xy`](https://github.com/0age/Pr000xy), including [`Create2Factory`](https://github.com/0age/Pr000xy/blob/master/contracts/Create2Factory.sol). zkSync support added by [dhruvinparikh](https://github.com/dhruvinparikh).

PRs welcome!
