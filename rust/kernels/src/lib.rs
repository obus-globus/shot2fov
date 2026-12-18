//! Rust kernels for shot2fov, exposed to Python with PyO3 (used by src/shot2fov/kernels.py). See ../PLAN.md.

pub mod cubes;
pub mod elsed;
pub mod fit;
pub mod num;
pub mod refine;
pub mod trf;

use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

/// what least_squares returns that shot2fov uses: x, cost, fun, jac (m x n), nfev, status
type LsqOut<'py> = (Bound<'py, PyArray1<f64>>, f64, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, usize, i32);

fn lsq_out<'py>(py: Python<'py>, s: trf::Solution) -> LsqOut<'py> {
    let n = s.x.len();
    let jac = Array2::from_shape_vec((n, s.m), s.jac).unwrap().reversed_axes();
    (s.x.into_pyarray(py), s.cost, s.fun.into_pyarray(py), jac.into_pyarray(py), s.nfev, s.status)
}

fn loss_of(name: &str) -> PyResult<trf::Loss> {
    match name {
        "cauchy" => Ok(trf::Loss::Cauchy),
        "soft_l1" => Ok(trf::Loss::SoftL1),
        _ => Err(pyo3::exceptions::PyValueError::new_err("loss must be cauchy or soft_l1")),
    }
}

struct LinesProblem<'a> {
    l: &'a fit::Lines,
    lb: Vec<f64>,
    ub: Vec<f64>,
}

impl trf::Problem for LinesProblem<'_> {
    fn fun(&mut self, x: &[f64]) -> Vec<f64> {
        let mut r = vec![0.0; self.l.len()];
        let mut k = vec![0i64; self.l.len()];
        self.l.residuals(x, &mut r, &mut k);
        r
    }
    fn jac(&mut self, x: &[f64], _f0: &[f64]) -> Vec<f64> {
        let mut j = vec![0.0; self.l.len() * x.len()];
        self.l.jacobian(x, &self.lb, &self.ub, &mut j);
        j
    }
}

struct CubesProblem<'a> {
    c: &'a cubes::Cubes,
    fine: bool,
    lb: Vec<f64>,
    ub: Vec<f64>,
}

impl trf::Problem for CubesProblem<'_> {
    fn fun(&mut self, x: &[f64]) -> Vec<f64> {
        self.c.residuals(x, self.fine).0
    }
    fn jac(&mut self, x: &[f64], _f0: &[f64]) -> Vec<f64> {
        self.c.jacobian(x, &self.lb, &self.ub, self.fine).0
    }
}

/// The lines of estimate.Lines (mid points, unit directions, sd with the floor, weights).
#[pyclass(name = "Lines")]
struct PyLines {
    l: fit::Lines,
}

#[pymethods]
impl PyLines {
    #[new]
    fn new(m: PyReadonlyArray2<f64>, u: PyReadonlyArray2<f64>, sd: PyReadonlyArray1<f64>, w: PyReadonlyArray1<f64>) -> Self {
        let m = m.as_array();
        let u = u.as_array();
        PyLines {
            l: fit::Lines {
                mx: m.column(0).to_vec(),
                my: m.column(1).to_vec(),
                ux: u.column(0).to_vec(),
                uy: u.column(1).to_vec(),
                w: w.as_array().to_vec(),
                sd: sd.as_array().to_vec(),
            },
        }
    }

    /// Lines.score_axes(d, f, sigma) for axes d of shape (H, 3, 3).
    #[pyo3(signature = (d, f, sigma, fast = false))]
    fn score_axes<'py>(&self, py: Python<'py>, d: PyReadonlyArray3<f64>, f: f64, sigma: f64, fast: bool) -> Bound<'py, PyArray1<f64>> {
        let grid = to_axes(&d);
        let out: Vec<f64> = py.detach(|| grid.iter().map(|a| if fast { self.l.score_fast(a, f, sigma) } else { self.l.score_one(a, f, sigma) }).collect());
        out.into_pyarray(py)
    }

    /// Coarse grid and Nelder-Mead for every focal length in fs: rows (yaw, pitch, score).
    #[pyo3(signature = (grid, gy, gp, fs, sigma_coarse, sigma, fast = false))]
    fn profile<'py>(&self, py: Python<'py>, grid: PyReadonlyArray3<f64>, gy: PyReadonlyArray1<f64>, gp: PyReadonlyArray1<f64>,
                    fs: PyReadonlyArray1<f64>, sigma_coarse: f64, sigma: f64, fast: bool) -> Bound<'py, PyArray2<f64>> {
        let g = to_axes(&grid);
        let (gy, gp, fs) = (gy.as_array().to_vec(), gp.as_array().to_vec(), fs.as_array().to_vec());
        let rows = py.detach(|| fit::profile(&self.l, &g, &gy, &gp, &fs, sigma_coarse, sigma, fast));
        let mut a = Array2::<f64>::zeros((rows.len(), 3));
        for (i, r) in rows.iter().enumerate() {
            for j in 0..3 {
                a[[i, j]] = r[j];
            }
        }
        a.into_pyarray(py)
    }

    /// Nelder-Mead (as from_lines calls scipy's) from each start (k, 2) at focal length f: rows
    /// (yaw, pitch, score). For the profile with numpy choosing the starts (np.argsort breaks ties
    /// in its own way, see PLAN.md).
    #[pyo3(signature = (starts, f, sigma, fast = false))]
    fn nelder_mead<'py>(&self, py: Python<'py>, starts: PyReadonlyArray2<f64>, f: f64, sigma: f64, fast: bool) -> Bound<'py, PyArray2<f64>> {
        let s = starts.as_array();
        let mut a = Array2::<f64>::zeros((s.shape()[0], 3));
        for i in 0..s.shape()[0] {
            let mut fun = |x: &[f64; 2]| {
                let ax = fit::axes(x[0], x[1]);
                -(if fast { self.l.score_fast(&ax, f, sigma) } else { self.l.score_one(&ax, f, sigma) })
            };
            let (x, fv) = fit::nelder_mead(&mut fun, [s[[i, 0]], s[[i, 1]]], 2e-4, 1e-7);
            a[[i, 0]] = x[0];
            a[[i, 1]] = x[1];
            a[[i, 2]] = -fv;
        }
        a.into_pyarray(py)
    }

    /// Lines.residuals(x): (r, axis index).
    fn residuals<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<f64>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>) {
        let x = x.as_array().to_vec();
        let n = self.l.len();
        let mut r = vec![0.0; n];
        let mut k = vec![0i64; n];
        self.l.residuals(&x, &mut r, &mut k);
        (r.into_pyarray(py), k.into_pyarray(py))
    }

    /// Only the residuals (for least_squares' fun).
    fn fun<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<f64>) -> Bound<'py, PyArray1<f64>> {
        let x = x.as_array().to_vec();
        let n = self.l.len();
        let mut r = vec![0.0; n];
        let mut k = vec![0i64; n];
        self.l.residuals(&x, &mut r, &mut k);
        r.into_pyarray(py)
    }

    /// least_squares(residuals, x0, bounds=(lb, ub), loss, f_scale, x_scale) in Rust (trf.rs).
    #[pyo3(signature = (x0, lb, ub, x_scale, loss, f_scale, max_nfev = None))]
    #[allow(clippy::too_many_arguments)]
    fn least_squares<'py>(&self, py: Python<'py>, x0: Vec<f64>, lb: Vec<f64>, ub: Vec<f64>, x_scale: Vec<f64>, loss: &str, f_scale: f64,
                          max_nfev: Option<usize>) -> PyResult<LsqOut<'py>> {
        let loss = loss_of(loss)?;
        let mut pr = LinesProblem { l: &self.l, lb: lb.clone(), ub: ub.clone() };
        let s = py.detach(|| trf::least_squares(&mut pr, &x0, &lb, &ub, &x_scale, loss, f_scale, max_nfev));
        Ok(lsq_out(py, s))
    }

    /// The Jacobian least_squares would take by 2-point finite differences within bounds lb, ub.
    fn jac<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<f64>, lb: PyReadonlyArray1<f64>, ub: PyReadonlyArray1<f64>) -> Bound<'py, PyArray2<f64>> {
        let x = x.as_array().to_vec();
        let (lb, ub) = (lb.as_array().to_vec(), ub.as_array().to_vec());
        let m = self.l.len();
        let mut j = vec![0.0; m * x.len()];
        self.l.jacobian(&x, &lb, &ub, &mut j);
        // laid out as scipy's approx_derivative leaves it (the transpose of a C array): BLAS rounds J.T @ f by layout
        Array2::from_shape_vec((x.len(), m), j).unwrap().reversed_axes().into_pyarray(py)
    }
}

fn to_axes(d: &PyReadonlyArray3<f64>) -> Vec<[[f64; 3]; 3]> {
    let d = d.as_array();
    (0..d.shape()[0]).map(|h| {
        let mut a = [[0.0; 3]; 3];
        for k in 0..3 {
            for c in 0..3 {
                a[k][c] = d[[h, k, c]];
            }
        }
        a
    }).collect()
}

/// lines.refine(gray, seg): [(points (n, 2), weights (n,) float32)].
#[pyfunction]
#[pyo3(name = "refine")]
fn refine_py<'py>(py: Python<'py>, gray: PyReadonlyArray2<u8>, seg: PyReadonlyArray2<f64>) -> Vec<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f32>>)> {
    let g = gray.as_array();
    let (h, w) = (g.shape()[0], g.shape()[1]);
    let px: Vec<f32> = g.iter().map(|&v| v as f32).collect();
    let s = seg.as_array();
    let segs: Vec<[f64; 4]> = (0..s.shape()[0]).map(|i| [s[[i, 0]], s[[i, 1]], s[[i, 2]], s[[i, 3]]]).collect();
    let out = py.detach(|| refine::refine(&refine::Gray { px: &px, w, h }, &segs));
    out.into_iter().map(|(p, wt)| {
        let mut a = Array2::<f64>::zeros((p.len(), 2));
        for (i, q) in p.iter().enumerate() {
            a[[i, 0]] = q[0];
            a[[i, 1]] = q[1];
        }
        (a.into_pyarray(py), Array1::from_vec(wt).into_pyarray(py))
    }).collect()
}

/// Line segments of a grey picture by the pure-Rust LSD of the lsdetect crate: rows (x1, y1, x2, y2),
/// for comparison with cv2.createLineSegmentDetector (same defaults: scale 0.8, tolerance 22.5 degrees).
#[cfg(feature = "lsd")]
#[pyfunction]
fn lsd<'py>(py: Python<'py>, gray: PyReadonlyArray2<u8>, scale: f64) -> Bound<'py, PyArray2<f64>> {
    let g = gray.as_array();
    let (h, w) = (g.shape()[0], g.shape()[1]);
    let px: Vec<u8> = g.iter().cloned().collect();
    let segs = py.detach(|| lsdetect::detect(&px, w, h, scale).unwrap());
    let mut a = Array2::<f64>::zeros((segs.len(), 4));
    for (i, s) in segs.iter().enumerate() {
        a[[i, 0]] = s.x1;
        a[[i, 1]] = s.y1;
        a[[i, 2]] = s.x2;
        a[[i, 3]] = s.y2;
    }
    a.into_pyarray(py)
}

/// ELSED line segments of an 8-bit grey picture, blurred by the caller: rows (x0, y0, x1, y1) and
/// their salience, both float32, as pyelsed.detect gives them (elsed.rs; the thresholds are those of
/// ELSEDParams and are converted to its types).
#[pyfunction]
#[pyo3(name = "elsed", signature = (gray, gradient_threshold = 30.0, min_line_len = 15, line_fit_err_threshold = 0.2,
                    px_to_segment_dist_th = 1.5, validation_th = 0.15, validate = true, treat_junctions = true))]
#[allow(clippy::too_many_arguments)]
fn elsed_py<'py>(py: Python<'py>, gray: PyReadonlyArray2<u8>, gradient_threshold: f32, min_line_len: i32, line_fit_err_threshold: f64,
              px_to_segment_dist_th: f64, validation_th: f64, validate: bool, treat_junctions: bool)
              -> (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>) {
    let g = gray.as_array();
    let (h, w) = (g.shape()[0], g.shape()[1]);
    let px: Vec<u8> = g.iter().cloned().collect();
    let par = elsed::Params {
        gradient_threshold: gradient_threshold as i16,
        min_line_len,
        line_fit_err_threshold: line_fit_err_threshold as f32,
        px_to_segment_dist_th: px_to_segment_dist_th as f32,
        validation_th,
        validate,
        treat_junctions,
        ..Default::default()
    };
    let (segs, sal) = py.detach(|| elsed::detect(&px, w, h, &par));
    let mut a = Array2::<f32>::zeros((segs.len(), 4));
    for (i, s) in segs.iter().enumerate() {
        for k in 0..4 {
            a[[i, k]] = s[k];
        }
    }
    (a.into_pyarray(py), Array1::from_vec(sal).into_pyarray(py))
}

/// The cubes of one fit (cubes._fit): blobs as (points (n, 2), sqrt of weights (n,), sample indices,
/// distance map (float32), its origin), and the association of the fine stage.
#[pyclass(name = "Cubes")]
struct PyCubes {
    c: cubes::Cubes,
}

#[pymethods]
impl PyCubes {
    #[new]
    fn new(blobs: Vec<(PyReadonlyArray2<f64>, PyReadonlyArray1<f64>, PyReadonlyArray1<i64>, PyReadonlyArray2<f32>, PyReadonlyArray1<f64>)>) -> Self {
        let bl = blobs.iter().map(|(pts, rw, sample, dist, origin)| {
            let p = pts.as_array();
            let points: Vec<[f64; 2]> = (0..p.shape()[0]).map(|i| [p[[i, 0]], p[[i, 1]]]).collect();
            let d = dist.as_array();
            let o = origin.as_array();
            cubes::Blob {
                sample: sample.as_array().iter().map(|&i| points[i as usize]).collect(),
                points,
                root_w: rw.as_array().to_vec(),
                dist: d.iter().cloned().collect(),
                dw: d.shape()[1],
                dh: d.shape()[0],
                origin: [o[0], o[1]],
            }
        }).collect();
        PyCubes { c: cubes::Cubes::new(bl) }
    }

    /// the association (per blob: edge id 0-11 or -1 for every point), as _by_edge takes it
    fn set_assoc(&mut self, assoc: Vec<PyReadonlyArray1<i64>>) {
        self.c.assoc = assoc.iter().map(|a| {
            let a = a.as_array();
            let keep: Vec<usize> = (0..a.len()).filter(|&i| a[i] >= 0).collect();
            let mut groups = Vec::new();
            for e in 0..12i64 {
                let idx: Vec<usize> = keep.iter().cloned().filter(|&i| a[i] == e).collect();
                if !idx.is_empty() {
                    groups.push((e as usize, idx));
                }
            }
            cubes::Assoc { keep, groups }
        }).collect();
    }

    fn chamfer<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<f64>) -> Bound<'py, PyArray1<f64>> {
        self.c.residuals(&x.as_array().to_vec(), false).0.into_pyarray(py)
    }

    fn fine<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<f64>) -> Bound<'py, PyArray1<f64>> {
        self.c.residuals(&x.as_array().to_vec(), true).0.into_pyarray(py)
    }

    /// least_squares on the chamfer (fine=False) or fine residuals, in Rust (trf.rs).
    #[pyo3(signature = (x0, lb, ub, x_scale, loss, f_scale, fine, max_nfev = None))]
    #[allow(clippy::too_many_arguments)]
    fn least_squares<'py>(&self, py: Python<'py>, x0: Vec<f64>, lb: Vec<f64>, ub: Vec<f64>, x_scale: Vec<f64>, loss: &str, f_scale: f64,
                          fine: bool, max_nfev: Option<usize>) -> PyResult<LsqOut<'py>> {
        let loss = loss_of(loss)?;
        let mut pr = CubesProblem { c: &self.c, fine, lb: lb.clone(), ub: ub.clone() };
        let s = py.detach(|| trf::least_squares(&mut pr, &x0, &lb, &ub, &x_scale, loss, f_scale, max_nfev));
        Ok(lsq_out(py, s))
    }

    fn jac<'py>(&self, py: Python<'py>, x: PyReadonlyArray1<f64>, lb: PyReadonlyArray1<f64>, ub: PyReadonlyArray1<f64>, fine: bool) -> Bound<'py, PyArray2<f64>> {
        let x = x.as_array().to_vec();
        let (j, m) = self.c.jacobian(&x, &lb.as_array().to_vec(), &ub.as_array().to_vec(), fine);
        Array2::from_shape_vec((x.len(), m), j).unwrap().reversed_axes().into_pyarray(py)
    }
}

#[pymodule]
fn shot2fov_kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLines>()?;
    m.add_class::<PyCubes>()?;
    m.add_function(wrap_pyfunction!(refine_py, m)?)?;
    m.add_function(wrap_pyfunction!(elsed_py, m)?)?;
    #[cfg(feature = "lsd")]
    m.add_function(wrap_pyfunction!(lsd, m)?)?;
    Ok(())
}
