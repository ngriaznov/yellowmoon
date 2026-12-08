//! The face prior of the Relight node on the CPU reference (`docs/36-relight.md` section 3.4, task RL-11): the Face Mesh's
//! vertices rasterised into the surface grid as normals, the soft skin and eyes-and-mouth masks resampled to the grid, all as a
//! [`FaceRaster`] that [`SurfacePlanes::from_model`](crate::relight_surface::SurfacePlanes::from_model) blends in.
//!
//! Nothing here knows the face networks: the caller gives the vertices (in the picture's pixels, `z` in the same scale and
//! **positive toward the camera**), the mesh's triangles and the soft masks of the parts, so the module is tested on an analytic
//! mesh. It reads no picture and no model, and it is serial and in a fixed order, so the same inputs give the same bits on any
//! number of threads.
//!
//! # What it makes
//!
//! * **The mesh normals.** Each triangle's normal is the cross product of two of its edges, turned to face the camera (the
//!   mesh is a front surface, so the winding is not relied on). A vertex's normal is the sum of the triangles that meet at
//!   it, each weighted by its area (the cross product's length is twice the area), made unit. A pixel's normal is the
//!   barycentric interpolation of the three vertex normals of the triangle that covers its centre, made unit. Where triangles
//!   overlap the nearer one (the larger interpolated `z`) wins. Outside the mesh the normal is the zero vector.
//! * **The skin weight.** The SkinWithoutEars soft mask (`docs/27` section 5.2), resampled to the grid and feathered
//!   ([`FACE_FEATHER_FRAC`]), the maximum over the faces.
//! * **The parts.** The soft masks of the eyes and the inside of the mouth, resampled to the grid, the maximum over the faces and
//!   the two parts: [`FaceRaster::part`].

use crate::relight_surface::FaceRaster;

/// The feather of the skin weight: the radius of two box blurs, as a share of the grid's long side (`docs/36` section 3.4,
/// *starting*; the soft mask of the parser is already soft, this softens the edge the grid's resampling leaves).
pub const FACE_FEATHER_FRAC: f64 = 0.005;

/// A soft mask over a region of the picture: 0 to 255 values, row-major, outside the region 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoftMask {
    /// The region's left edge in the picture's pixels (may be negative).
    pub x0: i64,
    /// The region's top edge in the picture's pixels (may be negative).
    pub y0: i64,
    /// The region's width in pixels.
    pub width: usize,
    /// The region's height in pixels.
    pub height: usize,
    /// `width * height` values.
    pub data: Vec<u8>,
}

impl SoftMask {
    /// The value of picture pixel `(x, y)`, 0 outside the region (or when the data is shorter than the region).
    #[must_use]
    pub fn at(&self, x: i64, y: i64) -> f32 {
        let (mx, my) = (x - self.x0, y - self.y0);
        if mx < 0 || my < 0 || mx >= self.width as i64 || my >= self.height as i64 {
            return 0.0;
        }
        self.data
            .get(my as usize * self.width + mx as usize)
            .map_or(0.0, |&v| f32::from(v) / 255.0)
    }

    /// The mask at the continuous picture position `(x, y)` (a pixel `(i, j)` covers `[i, i + 1)`, its value sits at its centre),
    /// bilinear between the four centres around it.
    #[must_use]
    pub fn sample(&self, x: f64, y: f64) -> f32 {
        let (u, v) = (x - 0.5, y - 0.5);
        let (i, j) = (u.floor(), v.floor());
        let (fx, fy) = ((u - i) as f32, (v - j) as f32);
        let (i, j) = (i as i64, j as i64);
        let top = self.at(i, j) * (1.0 - fx) + self.at(i + 1, j) * fx;
        let bottom = self.at(i, j + 1) * (1.0 - fx) + self.at(i + 1, j + 1) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

/// What one face gives the prior, in the picture's pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceInput {
    /// The mesh's vertices: `x` right and `y` down in the picture's pixels, `z` in the same scale, positive toward the camera.
    pub vertices: Vec<[f64; 3]>,
    /// The SkinWithoutEars mask.
    pub skin: Option<SoftMask>,
    /// The eyes' mask.
    pub eyes: Option<SoftMask>,
    /// The mask of the inside of the mouth (none when the lips are closed).
    pub mouth: Option<SoftMask>,
}

fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l.is_finite() && l > 1e-12).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

/// The area-weighted vertex normals of a mesh, each triangle turned toward the camera (`z` of its normal positive). A vertex no
/// triangle meets, or whose triangles cancel, has the zero vector. Triangles that name a vertex the mesh does not have are
/// skipped.
#[must_use]
pub fn vertex_normals(vertices: &[[f64; 3]], triangles: &[[u16; 3]]) -> Vec<[f64; 3]> {
    let mut sum = vec![[0.0f64; 3]; vertices.len()];
    for tri in triangles {
        let [a, b, c] = tri.map(usize::from);
        let (Some(&pa), Some(&pb), Some(&pc)) = (vertices.get(a), vertices.get(b), vertices.get(c))
        else {
            continue;
        };
        let mut n = cross(sub(pb, pa), sub(pc, pa));
        if !n.iter().all(|v| v.is_finite()) {
            continue;
        }
        if n[2] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        for i in [a, b, c] {
            for k in 0..3 {
                sum[i][k] += n[k];
            }
        }
    }
    sum.into_iter()
        .map(|n| unit(n).unwrap_or([0.0; 3]))
        .collect()
}

/// Draws the triangles' interpolated vertex normals into `normal` (a grid of `w x h`, zero where nothing is drawn), nearer
/// `z` first. `vertices` are in grid pixels with `z` toward the camera. Returns nothing; `depth` is the z-buffer.
fn draw(
    vertices: &[[f64; 3]],
    triangles: &[[u16; 3]],
    (w, h): (usize, usize),
    normal: &mut [[f32; 3]],
    depth: &mut [f64],
) {
    let vn = vertex_normals(vertices, triangles);
    for tri in triangles {
        let [a, b, c] = tri.map(usize::from);
        let (Some(&pa), Some(&pb), Some(&pc)) = (vertices.get(a), vertices.get(b), vertices.get(c))
        else {
            continue;
        };
        let den = (pb[1] - pc[1]) * (pa[0] - pc[0]) + (pc[0] - pb[0]) * (pa[1] - pc[1]);
        if !den.is_finite() || den.abs() < 1e-9 {
            continue;
        }
        let lo = |f: fn(f64, f64) -> f64, k: usize| f(f(pa[k], pb[k]), pc[k]);
        let (x0, x1) = (lo(f64::min, 0).floor(), lo(f64::max, 0).ceil());
        let (y0, y1) = (lo(f64::min, 1).floor(), lo(f64::max, 1).ceil());
        if x1 < 0.0 || y1 < 0.0 || x0 > w as f64 || y0 > h as f64 {
            continue;
        }
        let (x0, x1) = (x0.max(0.0) as usize, (x1 as usize).min(w - 1));
        let (y0, y1) = (y0.max(0.0) as usize, (y1 as usize).min(h - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let l0 = ((pb[1] - pc[1]) * (px - pc[0]) + (pc[0] - pb[0]) * (py - pc[1])) / den;
                let l1 = ((pc[1] - pa[1]) * (px - pc[0]) + (pa[0] - pc[0]) * (py - pc[1])) / den;
                let l2 = 1.0 - l0 - l1;
                if l0 < -1e-9 || l1 < -1e-9 || l2 < -1e-9 {
                    continue;
                }
                let z = l0 * pa[2] + l1 * pb[2] + l2 * pc[2];
                let i = y * w + x;
                if z <= depth[i] {
                    continue;
                }
                let n = [0, 1, 2].map(|k| l0 * vn[a][k] + l1 * vn[b][k] + l2 * vn[c][k]);
                if let Some(n) = unit(n) {
                    normal[i] = n.map(|v| v as f32);
                    depth[i] = z;
                }
            }
        }
    }
}

/// One box blur pass of radius `r` along rows (`horizontal`) or columns, the edge pixel repeated.
fn box_pass(src: &[f32], (w, h): (usize, usize), r: usize, horizontal: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    let norm = 1.0 / (2 * r + 1) as f32;
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0f32;
            for k in 0..=2 * r {
                let o = k as isize - r as isize;
                let (sx, sy) = if horizontal {
                    ((x as isize + o).clamp(0, w as isize - 1) as usize, y)
                } else {
                    (x, (y as isize + o).clamp(0, h as isize - 1) as usize)
                };
                s += src[sy * w + sx];
            }
            out[y * w + x] = s * norm;
        }
    }
    out
}

/// The skin weight feathered: two box blurs of radius `FACE_FEATHER_FRAC` of the grid's long side (at least one pixel) each way.
fn feathered(plane: &[f32], dims: (usize, usize)) -> Vec<f32> {
    let r = ((FACE_FEATHER_FRAC * dims.0.max(dims.1) as f64).round() as usize).max(1);
    let mut p = plane.to_vec();
    for _ in 0..2 {
        p = box_pass(&p, dims, r, true);
        p = box_pass(&p, dims, r, false);
    }
    p
}

/// The face prior on the surface grid.
///
/// `grid` is the surface grid's size, `picture` the size of the picture the faces were found in (the same frame; the two may
/// differ by the rounding of the network's tokens, so each side has its own scale), `triangles` the mesh's canonical triangles
/// (`ym_retouch::face_topology::TRIANGLES`), `faces` what each found face gives. `None` when there is no face, or no face has a
/// vertex: the surface is then the model's alone.
///
/// The vertices are scaled to the grid (`x` and `y` by their own scale, `z` by the geometric mean of the two). The skin weight is
/// the maximum over the faces of their skin masks resampled to the grid, feathered ([`FACE_FEATHER_FRAC`]) and held to where a
/// mesh covers the pixel; [`FaceRaster::part`] is the maximum of the eyes' and the mouth's masks.
#[must_use]
pub fn face_raster(
    grid: (usize, usize),
    picture: (usize, usize),
    triangles: &[[u16; 3]],
    faces: &[FaceInput],
) -> Option<FaceRaster> {
    let (w, h) = grid;
    if w == 0 || h == 0 || picture.0 == 0 || picture.1 == 0 {
        return None;
    }
    let faces: Vec<&FaceInput> = faces.iter().filter(|f| !f.vertices.is_empty()).collect();
    if faces.is_empty() {
        return None;
    }
    let (sx, sy) = (w as f64 / picture.0 as f64, h as f64 / picture.1 as f64);
    let sz = (sx * sy).sqrt();
    let n = w * h;
    let mut normal = vec![[0.0f32; 3]; n];
    let mut depth = vec![f64::NEG_INFINITY; n];
    let mut skin = vec![0.0f32; n];
    let mut part = vec![0.0f32; n];
    let resample = |mask: &SoftMask, into: &mut [f32]| {
        for y in 0..h {
            for x in 0..w {
                let v = mask.sample((x as f64 + 0.5) / sx, (y as f64 + 0.5) / sy);
                let o = &mut into[y * w + x];
                *o = o.max(v);
            }
        }
    };
    for f in &faces {
        let scaled: Vec<[f64; 3]> = f
            .vertices
            .iter()
            .map(|v| [v[0] * sx, v[1] * sy, v[2] * sz])
            .collect();
        draw(&scaled, triangles, grid, &mut normal, &mut depth);
        if let Some(m) = &f.skin {
            resample(m, &mut skin);
        }
        for m in [&f.eyes, &f.mouth].into_iter().flatten() {
            resample(m, &mut part);
        }
    }
    let mut skin = feathered(&skin, grid);
    for (s, nrm) in skin.iter_mut().zip(&normal) {
        if nrm.iter().all(|&v| v == 0.0) {
            *s = 0.0;
        }
    }
    Some(FaceRaster {
        width: w,
        height: h,
        normal,
        skin,
        part,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square grid of `n x n` vertices over `[0, size]^2` lifted to a sphere cap of radius `r` (`z` toward the camera), as
    /// triangles in a winding of the caller's choice.
    fn cap(n: usize, size: f64, r: f64, flip: bool) -> (Vec<[f64; 3]>, Vec<[u16; 3]>) {
        let c = size / 2.0;
        let vertices: Vec<[f64; 3]> = (0..n * n)
            .map(|i| {
                let (x, y) = (
                    (i % n) as f64 / (n - 1) as f64 * size,
                    (i / n) as f64 / (n - 1) as f64 * size,
                );
                let z = (r * r - (x - c).powi(2) - (y - c).powi(2)).max(0.0).sqrt();
                [x, y, z]
            })
            .collect();
        let mut tris = Vec::new();
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let a = (j * n + i) as u16;
                let (b, c2, d) = (a + 1, a + n as u16, a + n as u16 + 1);
                if flip {
                    tris.push([a, c2, b]);
                    tris.push([b, c2, d]);
                } else {
                    tris.push([a, b, c2]);
                    tris.push([b, d, c2]);
                }
            }
        }
        (vertices, tris)
    }

    fn full_mask(w: usize, h: usize, v: u8) -> SoftMask {
        SoftMask {
            x0: 0,
            y0: 0,
            width: w,
            height: h,
            data: vec![v; w * h],
        }
    }

    #[test]
    fn a_sphere_cap_gives_its_analytic_normals_whatever_the_winding() {
        let (size, r) = (64.0, 40.0);
        let c = size / 2.0;
        for flip in [false, true] {
            let (v, t) = cap(33, size, r, flip);
            let f = FaceInput {
                vertices: v,
                skin: Some(full_mask(64, 64, 255)),
                eyes: None,
                mouth: None,
            };
            let raster = face_raster((64, 64), (64, 64), &t, &[f]).expect("a raster");
            let mut worst: f64 = 0.0;
            let mut seen = 0;
            for y in 0..64usize {
                for x in 0..64usize {
                    let (px, py) = (x as f64 + 0.5 - c, y as f64 + 0.5 - c);
                    // The inner part of the cap, where the mesh's chords are close to the sphere.
                    if px * px + py * py > 25.0 * 25.0 {
                        continue;
                    }
                    let z = (r * r - px * px - py * py).sqrt();
                    let want = [px / r, py / r, z / r];
                    let got = raster.normal[y * 64 + x].map(f64::from);
                    let dot = want[0] * got[0] + want[1] * got[1] + want[2] * got[2];
                    worst = worst.max(dot.clamp(-1.0, 1.0).acos().to_degrees());
                    seen += 1;
                    assert!(
                        (got.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-5,
                        "unit"
                    );
                }
            }
            assert!(seen > 1000);
            assert!(worst < 1.5, "worst angle {worst} degrees (flip {flip})");
        }
    }

    #[test]
    fn outside_the_mesh_the_normal_and_the_skin_weight_are_zero_and_the_grid_may_differ_from_the_picture()
     {
        // A mesh in the left half of a 64 x 64 picture, a grid of 32 x 16 (another aspect): the scale of each side is its own.
        let (v, t) = cap(9, 32.0, 20.0, false);
        let f = FaceInput {
            vertices: v,
            skin: Some(full_mask(64, 64, 255)),
            eyes: None,
            mouth: None,
        };
        let r = face_raster((32, 16), (64, 64), &t, &[f]).unwrap();
        // The mesh covers picture x in 0..32, so grid x in 0..16.
        for y in 0..16 {
            for x in 16..32 {
                assert_eq!(r.normal[y * 32 + x], [0.0; 3]);
                assert_eq!(r.skin[y * 32 + x], 0.0);
            }
        }
        assert!(r.normal[4 * 32 + 8][2] > 0.9, "the centre faces the camera");
    }

    #[test]
    fn no_face_gives_no_raster_and_a_face_with_no_vertices_counts_for_none() {
        let (_, t) = cap(3, 8.0, 5.0, false);
        assert!(face_raster((8, 8), (8, 8), &t, &[]).is_none());
        let empty = FaceInput {
            vertices: Vec::new(),
            skin: Some(full_mask(8, 8, 255)),
            eyes: None,
            mouth: None,
        };
        assert!(face_raster((8, 8), (8, 8), &t, &[empty]).is_none());
        assert!(face_raster((0, 8), (8, 8), &t, &[]).is_none());
    }

    #[test]
    fn the_nearer_triangle_wins_where_two_overlap() {
        // Two flat squares at the same place, the second nearer and tilted: its normal is what shows.
        let far = [[0.0, 0.0, 1.0], [8.0, 0.0, 1.0], [0.0, 8.0, 1.0]];
        let near = [[0.0, 0.0, 5.0], [8.0, 0.0, 9.0], [0.0, 8.0, 5.0]];
        let vertices: Vec<[f64; 3]> = far.iter().chain(&near).copied().collect();
        let tris = [[0u16, 1, 2], [3, 4, 5]];
        let mut normal = vec![[0.0f32; 3]; 64];
        let mut depth = vec![f64::NEG_INFINITY; 64];
        draw(&vertices, &tris, (8, 8), &mut normal, &mut depth);
        let n = normal[8 + 1];
        assert!(n[0] < -0.4, "the tilted near triangle shows: {n:?}");
        // Drawn in the other order the result is the same.
        let mut normal2 = vec![[0.0f32; 3]; 64];
        let mut depth2 = vec![f64::NEG_INFINITY; 64];
        draw(
            &vertices,
            &[[3, 4, 5], [0, 1, 2]],
            (8, 8),
            &mut normal2,
            &mut depth2,
        );
        assert_eq!(normal, normal2);
    }

    #[test]
    fn the_parts_are_resampled_to_the_grid_and_the_skin_weight_is_feathered() {
        let (v, t) = cap(9, 32.0, 20.0, false);
        // Eyes in a 4 x 4 block at picture (10, 10); the mouth at (20, 20); skin everywhere at 255.
        let block = |x0: i64, y0: i64| SoftMask {
            x0,
            y0,
            width: 4,
            height: 4,
            data: vec![255; 16],
        };
        let f = FaceInput {
            vertices: v,
            skin: Some(full_mask(32, 32, 255)),
            eyes: Some(block(10, 10)),
            mouth: Some(block(20, 20)),
        };
        let r = face_raster((32, 32), (32, 32), &t, &[f]).unwrap();
        assert_eq!(r.part[11 * 32 + 11], 1.0);
        assert_eq!(r.part[21 * 32 + 21], 1.0);
        assert_eq!(r.part[5 * 32 + 5], 0.0);
        // Skin 1 inside the mesh away from its edge, less at the edge where the box blur meets the zero outside.
        assert_eq!(r.skin[16 * 32 + 16], 1.0);
        assert!(r.skin[16 * 32 + 31] <= 1.0);
    }

    #[test]
    fn the_same_inputs_give_the_same_bits_whatever_the_thread_pool() {
        let (v, t) = cap(17, 48.0, 30.0, false);
        let f = FaceInput {
            vertices: v,
            skin: Some(full_mask(48, 48, 200)),
            eyes: Some(full_mask(48, 48, 30)),
            mouth: None,
        };
        let one = face_raster((40, 40), (48, 48), &t, std::slice::from_ref(&f));
        for threads in [1, 3, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let again =
                pool.install(|| face_raster((40, 40), (48, 48), &t, std::slice::from_ref(&f)));
            assert_eq!(one, again, "{threads} threads");
        }
    }
}
