mod algebra;
mod bounded;
mod figure;
mod fitting;
mod handed;
mod morphs;
mod shapes;
mod tiles;
mod touching;

use figure::{Figure, Masses, Rules};
use fitting::{Fit, Task};
use handed::{Filled, Given};
use tiles::Skin;
use touching::{NEAR, close_to, few, standing};

const ROUNDS: usize = 3;

#[unsafe(no_mangle)]
pub extern "C" fn fitted(
    figure: &Figure,
    rules: &Rules,
    masses: &Masses,
    skin: &Skin,
    light: &Skin,
    task: &Task,
    mut x: Filled<f64>,
) {
    let mut fit = Fit::of(figure, rules, masses, (skin, light), task);
    fit.solve();
    for _ in 0..ROUNDS {
        if !fit.wrong() {
            break;
        }
        fit.solve();
    }
    let roots = fit.roots();
    fit.x.rotate_left(roots);
    x.copy_from_slice(&fit.x);
}

#[unsafe(no_mangle)]
pub extern "C" fn touched(
    skin: &Skin,
    bones: Given<[[f64; 4]; 3]>,
    shapes: Given<[f64; 30]>,
    mut near: Filled<usize>,
    mut off: Filled<f64>,
    mut watched: Filled<usize>,
    mut at: Filled<[f64; 3]>,
    mut many: Filled<[usize; 2]>,
) {
    let mut changes = tiles::Changes::default();
    skin.shape(&bones, &mut changes);
    let skin = &skin.changed(&changes);
    let (mut found, mut seen) = (0, 0);
    for (shape, many) in shapes.iter().zip(many.iter_mut()) {
        let (first, begun, mut close) = (found, seen, Vec::new());
        close_to(skin, &bones, shape, NEAR, |_, one| {
            if one.off < NEAR {
                close.push(one)
            }
        });
        close.sort_unstable_by_key(|one| one.vertex);
        for one in &close {
            (near[found], off[found]) = (one.vertex, one.off);
            found += 1;
        }
        few(skin, &mut close, |one| {
            (watched[seen], at[seen]) = (one.vertex, one.at);
            seen += 1;
        });
        *many = [found - first, seen - begun];
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn stood(
    light: &Skin,
    bones: Given<[[f64; 4]; 3]>,
    shapes: Given<[f64; 30]>,
    centre: &[f64; 3],
    mut out: Filled<f64>,
) -> f64 {
    let mut changes = tiles::Changes::default();
    light.shape(&bones, &mut changes);
    let light = &light.changed(&changes);
    let Some((inside, way)) = standing(light, &bones, shapes.iter(), centre) else {
        return f64::NAN;
    };
    out.copy_from_slice(&way.unwrap_or([0.0; 2]));
    inside
}
