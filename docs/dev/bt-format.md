# The .bt model export format

`.bt` is BeanTensor's versioned container for module trees. Compression is a from-scratch greedy LZ77 (64 KiB window, `Serialization/Lz77.{h,cpp}`); no external library is involved. A record is stored compressed only when its LZ form is smaller.

Tensor records carry the dtype; on load the record's dtype is authoritative and the rebuilt tensor is `convert_dtype`d to it before raw bytes land, so a save → load roundtrip is bit-exact per tensor on one machine.

## Version 1 byte layout (all integers little-endian)

```
magic        4 bytes   'B' 'T' '0' '1'
version      u32       1 = weights layout, 2 = checkpoint sections,
             3 = trailing metadata section; newer files raise
             UnsupportedVersion
flags        u32       v1: written 0. v2: bit 0 = gradients, bit 1 = Adam.
             v3: those, plus bit 2 = metadata section present
spec         recursive module node:
               type          u32 len + UTF-8 bytes (== Module::name())
               n_hyper       u32
               per hyper:    u32 klen + key bytes, u32 vlen + value bytes
               n_children    u32
               per child:    u32 namelen + registry name bytes, then spec
n_tensors    u32
records      n_tensors × tensor record, in this order:
               1. parameters — Module::named_parameters() subtree-flat order,
                  names already qualified ("0.weight", ...)
               2. state tensors — Module::state_tensors() per module, walked
                  via named_children(), names prefixed with the module path
                  ("0.running_mean", ...)
             per record:
               name          u32 len + bytes
               dtype         u8 tag (1=Int8 2=Int16 3=Int32 4=Int64 5=UInt16
                             6=UInt32 7=UInt64 8=Float16 9=BFloat16 10=Float32
                             11=Float64 12=Float16x2 13=BFloat16x2 14=Int4x2
                             15=UInt8; tags are append-only, never reassigned)
               rank          u32, then rank × u64 extents
               crc32         u32 (IEEE, over the RAW bytes)
               compression   u8 (0 = raw, 1 = LZ77 token stream)
               raw_size      u64
               stored_size   u64
               payload       stored_size bytes
```

LZ77 token stream: `0x00` + u8 count + count literal bytes (runs of 1..255); `0x01` + u8 (match_len − 3) + u16 LE offset (match_len 3..258, offset 1..65535); `0x02` end of stream. Every record is CRC-verified against its raw bytes after decode; the reader also rejects trailing bytes after the last record and any record whose name/dtype/shape disagrees with the rebuilt architecture.

## Version 2 checkpoint sections

`save(..., CheckpointLevel)` extends the file; section presence travels in the header's flags field (bit 0 = gradients, bit 1 = Adam), so readers know exactly what to expect. `Weights` writes a version-1 file (no sections, flags 0).

```
after the v1 tensor records:
grads     only when flags bit 0 set:
            u32 n (= parameter count), then per parameter, in parameter
            record order: u8 present; when 1, a tensor record whose name is
            "<param>/grad" (the grad buffer's own pinned dtype)
adam      only when flags bit 1 set:
            u32 n (= parameter count), then per parameter: u8 present; when 1,
            u64 step_count, then two tensor records "<param>/adam_m" and
            "<param>/adam_v" (the moment buffers, parameter dtype)
```

Load restores whatever sections exist, after the device move, via `Tensor::restore_grad` and `Tensor::adam_restore_moments` — a `Full` checkpoint resumes training bit-reproducibly (grads + moments + step counter). Adam state access is the C++-only `has_adam_state` / `adam_step_count` / `adam_moments` / `adam_restore_moments` surface on Tensor.

## Version 3 metadata section

`save(..., metadata)` carries ONE optional opaque blob the engine transports without parsing (btui writes its training config there as `key=value` lines). Any non-empty payload makes the file version 3 (flags gain bit 2 = metadata), so pre-v3 builds fail cleanly with `UnsupportedVersion`; empty metadata keeps the version 1/2 layout byte-identical. The section trails everything else:

```
extra     only in version-3 files:
            u32 n_extra_records
            per record:
              kind          u8 (1 = metadata; append-only — a v3 reader SKIPS
                            kinds it does not know, it does not reject them)
              name          u32 len + bytes ("btui.config" for the metadata
                            record)
              crc32         u32 (IEEE, over the payload)
              payload_size  u64
              payload       payload_size bytes
```

A known-kind record is CRC-verified on read (`read_metadata(path)` returns the payload, or "" when the file carries none); corrupted metadata is `CorruptFile`. The reader walks to the section via the framing alone (seek-skips stored payloads — no decompression).
