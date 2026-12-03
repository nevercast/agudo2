# RocketSimPy Soccar collision meshes

This directory contains the 16 collision-mesh files for the standard Soccar
arena used by RocketSim-compatible runtimes. These are an external,
game-derived asset snapshot. The project owner has approved this exact snapshot
for internal pre-P0 training only when baked into the private Agudo runtime
image. It is not included in Agudo wheels and is not approved for public image,
package, or asset redistribution.

## Provenance

| Field | Value |
|---|---|
| Upstream repository | [`pjsny/RocketSimPy`](https://github.com/pjsny/RocketSimPy) |
| Upstream path | [`collision_meshes/soccar`](https://github.com/pjsny/RocketSimPy/tree/b12a1bd6a088f8e3e48dd78de8f23e2ce0eb79b0/collision_meshes/soccar) |
| Immutable source revision | [`b12a1bd6a088f8e3e48dd78de8f23e2ce0eb79b0`](https://github.com/pjsny/RocketSimPy/commit/b12a1bd6a088f8e3e48dd78de8f23e2ce0eb79b0) |
| Mesh-file commit date | 2026-01-01T02:59:27Z |
| Download date | 2026-09-04 |
| Acquisition method | Direct HTTPS download from `raw.githubusercontent.com`, pinned to the immutable source revision above |
| Upstream repository license | [MIT](https://github.com/pjsny/RocketSimPy/blob/b12a1bd6a088f8e3e48dd78de8f23e2ce0eb79b0/LICENSE) |

The upstream MIT license covers the repository software. It does not by itself
establish that game-derived mesh data is licensed for redistribution. Preserve
this provenance record. The internal-use exception does not resolve or waive
that uncertainty.

## Integrity manifest

The following SHA-256 digests identify the exact local bytes.

| File | Bytes | SHA-256 |
|---|---:|---|
| `mesh_0.cmf` | 16,364 | `8764d43b87ba134cacf1be454d59d493630188e79c0d88639258b359bb511c4e` |
| `mesh_1.cmf` | 16,364 | `9d42e5db7cde5c7be0783c256e15e819bd09351fcb2debd3205e3d055073c993` |
| `mesh_2.cmf` | 16,364 | `762ec145db3c317d82314ad94af6f8b591e822c26860ed3c0ee106aba5591eee` |
| `mesh_3.cmf` | 16,364 | `0db5c559287bcd255b99e6f5db341b874ec9a5fcf6137247cf16d913e178db5c` |
| `mesh_4.cmf` | 18,236 | `92c3224da44f1a359140647845a44457df35541458b92485e7a3232bb596566a` |
| `mesh_5.cmf` | 18,236 | `776c24b1231b4f7ab5437af68e4cc1cc4d5cd7875b8cb386a67487162c3941a3` |
| `mesh_6.cmf` | 18,236 | `a2262bfa2bfacca3caf3a8334f02b9b52624056853cc33a1340a23c3a33804e6` |
| `mesh_7.cmf` | 18,236 | `c887df022d6a2b33e78a3cf8f5dd65d9cd61f4d72009781d40c32091119a06f3` |
| `mesh_8.cmf` | 416 | `3350567082d9a133f59f8471d941fde6cce20eb2b2bc26c2ab0566b7fb7a21e9` |
| `mesh_9.cmf` | 416 | `4864911a7f0a3add929f41cc8f676cde416dcc3c07ab08a30742c9893e8a6ce8` |
| `mesh_10.cmf` | 2,480 | `36cc44e14a0e500aeb6167a4d5fce449b218b3d941df3ca46f398d269b01af3d` |
| `mesh_11.cmf` | 2,480 | `7f4468be0b0835a48996f92d1a2398f1290acbf1152d39e1c53c2701d1fb6ce3` |
| `mesh_12.cmf` | 2,480 | `952a90a0ff27c2733d507e59bdca8600968276eddad9a41b47a689010e805118` |
| `mesh_13.cmf` | 2,480 | `b441f782f07e81c2444ed7a5c4ed618c26ef3e1940ac2c63c362154620631750` |
| `mesh_14.cmf` | 416 | `085f7533c53a73da664c129c3b1c93f5ce08ceb302aa5b993ff5fe95af5d6ae8` |
| `mesh_15.cmf` | 416 | `21c1d1eb450f9e09ee8d7d55e1d41bf563518f9b2deb2ab5369c47139faa2e4a` |

To re-check the snapshot on PowerShell:

```powershell
Get-ChildItem -Filter '*.cmf' | Get-FileHash -Algorithm SHA256
```
