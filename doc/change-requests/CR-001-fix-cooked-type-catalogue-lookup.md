# CR-001: Fix cooked type catalogue lookup for accessors with differing names

Behaviour change: Register accessors obtained through `PyDevice` look up the
cooked data type by the requested register path instead of the accessor name.
This fixes Python access to DOOCS properties and other registers whose accessor
name differs from the catalogue key.

Baseline: c05500d82a39f3b3af655d093c8150f0395d34b5

Status: DONE

## Requirements

`PyDevice` accessor creation must succeed when an accessor reports a name that
is not a catalogue key, i.e. the path under which the register is listed in the
device register catalogue.

- `PyDevice` looks up the register catalogue entry by the register path
  requested by the caller, not by the accessor's `getName()`.
- The catalogue entry's `getDataDescriptor().minimumDataType()` provides the
  cooked data type stored in the Python accessor.

## Specifications

### PyDevice (modified)

Location: include/PyDevice.h (modified), src/PyDevice.cc (modified)

- `storeCookedType(PyAccessorType& pyAcc, const std::string& registerPathName)`
  in `include/PyDevice.h`.
  - Look up `registerPathName` in the device register catalogue instead of
    `pyAcc.getName()`.
  - Store the lookup result's `getDataDescriptor().minimumDataType()`.
- `getScalarRegisterAccessor`, `getOneDRegisterAccessor` and
  `getTwoDRegisterAccessor` in `src/PyDevice.cc`.
  - Pass the method's `registerPathName` argument to `storeCookedType`.

## Test plan

- `tests/testAccessorCatalogueLookup.py` (new)
  - Fixture `tests/deviceInformation/bitRange.jmap` (new):
    - Opened directly as
      `da.Device("(dummy:bitRange?map=./deviceInformation/bitRange.jmap)")`.
    - Declares a writable 32-bit parent register and a scalar bit-range
      register at the same address, with 8 bits at shift 8, 4 fractional bits
      and signed, plus a writable 32-bit parent and bit-range pair with two
      elements.
    - The bit-range accessor reports its numeric target path (starting with
      `/#/`), which differs from its catalogue key and is not the requested
      path.
  - `testScalarAccessorNameDiffersFromCatalogueKey`
    - Request a scalar accessor for the bit-range register with `np.int32` and
      `AccessMode.raw`.
    - Check accessor creation succeeds and `getName()` differs from the
      requested path and starts with `/#/`.
    - Write the parent register with raw word `0x1800`, read the bit-range
      accessor and check `getAsCooked() == 1.5`.
    - Covers the `storeCookedType` lookup in `PyDevice` and reading through an
      accessor with a differing name.
    - A lookup by accessor name finds the synthetic 32-bit target register,
      yielding integer cooked type and value `24`, so the assertion fails at
      the baseline.
  - `testOneDAccessorNameDiffersFromCatalogueKey`
    - Request a one-dimensional accessor for the two-element bit-range
      register with `np.int32` and `AccessMode.raw`.
    - Check accessor creation succeeds and `getName()` differs from the
      requested path and starts with `/#/`.
    - Write the parent register with raw words `[0x1800, 0x2800]`, read the
      bit-range accessor and check `getAsCooked()` gives `1.5` and `2.5`.
    - Covers the `getOneDRegisterAccessor` call to `storeCookedType` and
      reading through a differing-name accessor.
  - Coverage statement: the `getTwoDRegisterAccessor` call site is tested only
    with equal names, because bit-range decorators wrap scalar and 1D accessors
    only; `tests/testTwoDRegisterAccessor.py` exercises that call.
  - The test ends in `unittest.main()` and is discovered by the root
    `CMakeLists.txt` glob of `tests/*.py`.
