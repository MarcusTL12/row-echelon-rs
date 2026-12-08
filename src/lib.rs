use std::{mem, ops::MulAssign, slice};

use ndarray::{ArrayViewMut1, ArrayViewMut2, s};
use num_traits::{Inv, Num, Signed};

fn _slice_to_bytes<T>(v: &[T]) -> &[u8] {
    let n = size_of_val(v);
    let p = unsafe { mem::transmute::<*const T, *const u8>(v.as_ptr()) };

    unsafe { slice::from_raw_parts(p, n) }
}

fn _slice_to_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    let n = size_of_val(v);
    let p = unsafe { mem::transmute::<*mut T, *mut u8>(v.as_mut_ptr()) };

    unsafe { slice::from_raw_parts_mut(p, n) }
}

fn _swap_elements_raw<T>(v1: &mut [T], v2: &mut [T]) {
    let v1 = _slice_to_bytes_mut(v1);
    let v2 = _slice_to_bytes_mut(v2);

    for (x1, x2) in v1.iter_mut().zip(v2) {
        mem::swap(x1, x2);
    }
}

fn swap_elements<T>(mut v1: ArrayViewMut1<T>, mut v2: ArrayViewMut1<T>) {
    for (x1, x2) in v1.iter_mut().zip(&mut v2) {
        mem::swap(x1, x2);
    }
}

pub fn row_echelon_inplace<
    T: Num + Signed + Ord + Copy + Inv<Output = T> + MulAssign + 'static,
>(
    mut mat: ArrayViewMut2<T>,
    reduced: bool,
) -> [Vec<usize>; 2] {
    let (h, w) = mat.dim();

    let mut pivots = Vec::new();
    let mut free_variables = Vec::new();

    for j in 0..w {
        let max_i = mat
            .column(j)
            .iter()
            .enumerate()
            .skip(pivots.len())
            .max_by_key(|(_, x)| x.abs())
            .unwrap()
            .0;

        let pivot_scalar = mat[[max_i, j]];

        if pivot_scalar.is_zero() {
            free_variables.push(j);
            continue;
        }

        let i = pivots.len();

        pivots.push(j);

        if i != max_i {
            let (row_i, row_maxi) =
                mat.multi_slice_mut((s![i, ..], s![max_i, ..]));

            swap_elements(row_i, row_maxi);
        }

        let s = pivot_scalar.inv();
        for x in mat.row_mut(i) {
            *x *= s;
        }

        if reduced {
            for k in 0..i {
                let (ri, mut rk) =
                    mat.multi_slice_mut((s![i, j..], s![k, j..]));
                let x = rk[0];
                rk.scaled_add(-x, &ri);
            }
        }

        for k in i + 1..h {
            let (ri, mut rk) = mat.multi_slice_mut((s![i, j..], s![k, j..]));
            let x = rk[0];
            rk.scaled_add(-x, &ri);
        }

        if pivots.len() == h {
            break;
        }
    }

    [pivots, free_variables]
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;
    use num_rational::Rational64;
    use num_traits::FromPrimitive;

    use crate::{_slice_to_bytes, row_echelon_inplace};

    #[test]
    fn test1() {
        let v = &[3u32, 1, 4, 1, 5];
        let b = _slice_to_bytes(v);

        assert_eq!(b.len(), v.len() * 4);
    }

    #[test]
    fn test2() {
        let mut mat = Array2::zeros([3, 4]);
        let values = [2, 1, -1, 8, -3, -1, 2, -11, -2, 1, 2, -3];

        for (x, &v) in mat.iter_mut().zip(&values) {
            *x = Rational64::from_i64(v).unwrap();
        }

        println!("{mat:5}\n");

        let pivots = row_echelon_inplace(mat.view_mut(), true);

        println!("{mat:5}\n");

        println!("{pivots:?}");
    }
}
