pub const FEW: usize = 6;
const NOTHING: f64 = 1e-12;

#[derive(Default)]
pub struct Shares {
    pub may: Vec<usize>,
    pub stiff: Vec<f64>,
    on: Vec<usize>,
    root: Vec<f64>,
    level: Vec<f64>,
    levels: f64,
    found: Vec<f64>,
}

impl Shares {
    pub fn begin(&mut self, w: &[f64]) {
        self.on.clear();
        self.on.extend((0..w.len()).filter(|j| w[*j] > 0.0));
        self.factored();
    }

    fn solved(root: &[f64], out: &mut [f64]) {
        let m = out.len();
        for i in 0..m {
            let row = &root[i * m..][..=i];
            out[i] = row.iter().zip(&out[..i]).fold(out[i], |left, (l, x)| (-l).mul_add(*x, left)) * row[i];
        }
        for i in (0..m).rev() {
            out[i] *= root[i * m + i];
            let (now, row) = (out[i], &root[i * m..][..i]);
            row.iter().zip(out.iter_mut()).for_each(|(l, x)| *x = (-l).mul_add(now, *x));
        }
    }

    fn factored(&mut self) {
        let (m, all) = (self.on.len(), self.may.len());
        self.root.resize(m * m, 0.0);
        for i in 0..m {
            let (above, own) = self.root.split_at_mut(i * m);
            for j in 0..i {
                let row = &above[j * m..][..=j];
                let given = self.stiff[self.on[i] * all + self.on[j]];
                own[j] = own[..j].iter().zip(row).fold(given, |left, (a, b)| (-a).mul_add(*b, left)) * row[j];
            }
            let given = self.stiff[self.on[i] * all + self.on[i]];
            own[i] = 1.0 / own[..i].iter().fold(given, |left, a| (-a).mul_add(*a, left)).sqrt();
        }
        self.level.clear();
        self.level.resize(m, 1.0);
        Self::solved(&self.root, &mut self.level);
        self.levels = self.level.iter().sum();
    }

    fn balanced(&mut self, pull: &[f64]) -> f64 {
        self.found.clear();
        self.found.extend(self.on.iter().map(|j| pull[*j]));
        Self::solved(&self.root, &mut self.found);
        let height = (1.0 - self.found.iter().sum::<f64>()) / self.levels;
        self.found.iter_mut().zip(&self.level).for_each(|(found, level)| *found = level.mul_add(height, *found));
        height
    }

    pub fn settle(&mut self, many: usize, pull: &[f64], w: &mut [f64]) {
        let all = self.may.len();
        let least = NOTHING * pull.iter().fold(0.0f64, |most, pull| most.max(pull.abs()));
        for _ in 0..4 * all + 8 {
            let height = self.balanced(pull);
            let mut stop: Option<(f64, usize)> = None;
            for (k, (j, now)) in self.on.iter().zip(&self.found).enumerate() {
                if *now <= 0.0 {
                    let by = w[*j] / (w[*j] - now);
                    if stop.is_none_or(|(first, _)| by < first) {
                        stop = Some((by, k));
                    }
                }
            }
            if let Some((by, k)) = stop {
                self.on.iter().zip(&self.found).for_each(|(j, now)| w[*j] += by * (now - w[*j]));
                w[self.on[k]] = 0.0;
                self.on.remove(k);
                self.factored();
                continue;
            }
            self.on.iter().zip(&self.found).for_each(|(j, now)| w[*j] = *now);
            let mut most = (-least, all);
            for j in (0..all).filter(|j| w[*j] == 0.0) {
                let row = &self.stiff[j * all..][..all];
                let held = row.iter().zip(w.iter()).fold(-pull[j], |sum, (d, w)| d.mul_add(*w, sum));
                if held - height < most.0 {
                    most = (held - height, j);
                }
            }
            if most.1 == all || self.on.len() == many {
                return;
            }
            let at = self.on.partition_point(|j| *j < most.1);
            self.on.insert(at, most.1);
            self.factored();
        }
    }

    pub fn choose(&mut self, many: usize, pull: &[f64], tie: f64, margin: f64, w: &mut [f64]) {
        let now: Vec<usize> = (0..w.len()).filter(|j| w[*j] > 0.0).collect();
        self.settle(w.len(), pull, w);
        if self.on.len() > many {
            let (mut from, mut best) = (self.on.clone(), None);
            if now.len() <= many {
                from.extend(now.iter().filter(|j| w[**j] == 0.0));
                from.sort();
                best = Some(self.best_of(&now, many, pull, tie));
            }
            let free = self.worth(pull, w);
            let found = self.best_of(&from, many, pull, tie);
            let best = best.filter(|now| now.worth - found.worth <= margin * (now.worth - free)).unwrap_or(found);
            w.fill(0.0);
            (0..best.many).for_each(|k| w[best.on[k]] = best.w[k]);
            self.on = best.on[..best.many].to_vec();
        }
        self.leave_the_rest();
    }

    pub fn leave_the_rest(&mut self) {
        let (stiff, on, all) = (&self.stiff, &self.on, self.may.len());
        self.stiff = on.iter().flat_map(|r| on.iter().map(move |q| stiff[r * all + q])).collect();
        self.may = on.iter().map(|j| self.may[*j]).collect();
        self.on = (0..self.may.len()).collect();
        self.factored();
    }

    fn worth(&self, pull: &[f64], w: &[f64]) -> f64 {
        let held =
            |j: usize| self.stiff[j * w.len()..][..w.len()].iter().zip(w).fold(0.0, |sum, (d, w)| d.mul_add(*w, sum));
        w.iter().enumerate().fold(0.0, |sum, (j, w)| (0.5 * held(j) - pull[j]).mul_add(*w, sum))
    }

    fn best_of(&self, from: &[usize], many: usize, pull: &[f64], tie: f64) -> Few {
        let mut trial =
            Trial { stiff: &self.stiff, pull, many, tie, few: Few::default(), best: f64::INFINITY, near: vec![] };
        trial.each_with(from);
        trial.near.swap_remove(0)
    }
}

#[derive(Clone, Copy, Default)]
struct Few {
    many: usize,
    on: [usize; FEW],
    root: [[f64; FEW]; FEW],
    pulled: [f64; FEW],
    level: [f64; FEW],
    w: [f64; FEW],
    worth: f64,
}

impl Few {
    fn join(&mut self, j: usize, stiff: &[f64], pull: f64) {
        let m = self.many;
        let (mut left, mut pulled, mut level) = (stiff[j], pull, 1.0);
        for k in 0..m {
            let mut along = stiff[self.on[k]];
            for i in 0..k {
                along = (-self.root[m][i]).mul_add(self.root[k][i], along);
            }
            along *= self.root[k][k];
            self.root[m][k] = along;
            left = (-along).mul_add(along, left);
            pulled = (-along).mul_add(self.pulled[k], pulled);
            level = (-along).mul_add(self.level[k], level);
        }
        let root = 1.0 / left.sqrt();
        (self.root[m][m], self.pulled[m], self.level[m]) = (root, pulled * root, level * root);
        (self.on[m], self.many) = (j, m + 1);
        self.balance();
    }

    fn balance(&mut self) {
        let (mut both, mut levels, mut pulls) = (0.0, 0.0, 0.0);
        for k in 0..self.many {
            both = self.level[k].mul_add(self.pulled[k], both);
            levels = self.level[k].mul_add(self.level[k], levels);
            pulls = self.pulled[k].mul_add(self.pulled[k], pulls);
        }
        let height = (1.0 - both) / levels;
        self.worth = 0.5 * (height * height * levels - pulls);
        for k in 0..self.many {
            self.w[k] = height.mul_add(self.level[k], self.pulled[k]);
        }
    }

    fn all_positive(&mut self) -> bool {
        for i in (0..self.many).rev() {
            let left = (i + 1..self.many).fold(self.w[i], |left, k| (-self.root[k][i]).mul_add(self.w[k], left));
            self.w[i] = left * self.root[i][i];
            if self.w[i] <= 0.0 {
                return false;
            }
        }
        true
    }
}

struct Trial<'a> {
    stiff: &'a [f64],
    pull: &'a [f64],
    many: usize,
    tie: f64,
    few: Few,
    best: f64,
    near: Vec<Few>,
}

impl Trial<'_> {
    fn each_with(&mut self, from: &[usize]) {
        let all = self.pull.len();
        for (k, j) in from.iter().enumerate() {
            self.few.join(*j, &self.stiff[j * all..][..all], self.pull[*j]);
            if self.few.worth <= self.best + self.tie && self.few.all_positive() {
                self.best = self.best.min(self.few.worth);
                self.near.retain(|other| other.worth <= self.best + self.tie);
                self.near.push(self.few);
            }
            if self.few.many < self.many {
                self.each_with(&from[k + 1..]);
            }
            self.few.many -= 1;
        }
    }
}
