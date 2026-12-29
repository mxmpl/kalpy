# Fix object lifetimes in the bindings, construct matrices from numpy

Several bindings refer to memory that Python has already freed, or that Kaldi reuses. Depending on the case, this silently gives wrong values or crashes.
Best reviewed commit by commit.

The most visible case is reading archives. The readers returned a reference to their current value, which the next read overwrites:

```python
feats = dict(FeatureArchive("feats.ark"))  # corrupted matrices
x, y = archive["a"], archive["b"]          # x is y
```

Using each value before reading the next one was fine, and that's what kalpy does internally.

### Fixes

- Table readers: `Value()` returns a copy, for all the sequential and random access readers. Same for `LatticeHolder` and `CompactLatticeHolder`.
- Matrix views: `FloatSubMatrix`, `FloatSubVector` and their double versions, `Row`, `Range`, `RowRange` and `ColRange` keep the matrix or array that they point to alive. `FloatMatrix(array).Row(0)` could segfault.
- Objects that store references to their arguments now keep them alive (`py::keep_alive`): the decodables, the decoders, `TrainingGraphCompiler`, the online features that take a source, the deterministic on-demand FSTs, the lattice iterators, `PldaEstimator` and the ARPA parsers.
- Methods that return a reference to a member keep the object alive (`reference_internal`): `WaveData.Data`, `TransitionModel.GetTopo`, `HmmTopology.TopologyForPhone`, `LatticeFasterDecoder.GetOptions`, the symbol tables of FSTs, `Input.Stream` and `Output.Stream`...
- `PldaEstimator.estimate` returned the address of a local variable. It now returns the `Plda` itself.

### Double frees

Some Kaldi constructors take ownership of a pointer and delete it, but the Python object deletes it too. They now get their own copy (cheap for FSTs, OpenFst shares the data until one of them is modified):

- `TrainingGraphCompiler` and the lexicon FST. kalpy didn't crash only because `VectorFst.from_pynini` returned an FST that Python never freed.
- The `(config, fst)` constructors of `LatticeFasterOnlineDecoder`, `LatticeIncrementalDecoder` and `LatticeIncrementalOnlineDecoder`.
- `DecodableAmDiagGmmScaled` when `feats` is the last argument, and `ContextDependency(N, P, to_pdf)`.
- `CastOrConvertToVectorFst` now always returns a new FST.

Related fixes:

- `from_pynini`, `from_string`, `Read(source)`, `ReadFstKaldi`, `ReadFstKaldiGeneric` and `ReadAndPrepareLmFst` leaked the FST that they return. Python now owns it. In MFA, this leaked:
  - the decoding graphs that `PerSpeakerDecodeFunction` loads with `ConstFst.Read` inside its loop, and the per-speaker graphs built in `language_modeling/multiprocessing.py`;
  - an FST per utterance when compiling training graphs with interjections (transcript verification, VAD segmentation).
- `fst_rm_eps_local(fst, use_log=True)` deleted the FST and lost the result. It now modifies it in place.
- `ArpaLmCompiler.MutableFst` returns a reference to the FST of the compiler, that Python doesn't try to free.

### Matrices and vectors from numpy

- `FloatMatrix`, `DoubleMatrix`, `FloatVector` and `DoubleVector` can be constructed directly from a numpy array, of any dtype and memory layout. The data is copied. Vectors also accept lists; an int is still a size.
- `from_numpy` on matrices raises a `ValueError` when the array is not 2-dimensional or has a single zero dimension. It used to hit a `KALDI_ASSERT`, which aborts the process.

### Behavior changes

- Modifying the result of `reader.Value()` in place no longer changes the value held by the reader.
- Modifying an FST after giving it to `TrainingGraphCompiler` or to the constructors above no longer affects them.
- Arguments such as models and features stay in memory for as long as the decoder or decodable that uses them.

### Not in this PR

- `AgglomerativeClusterer` and `DecodeUtteranceLatticeFasterClass`, which store pointers to output arguments that pybind11 only keeps during the call.
- The nnet*, chain, online, online2 and kws bindings were not checked, apart from their table readers.
