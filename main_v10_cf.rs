// Codeforces 2291A | Multi-Agent Collaboration Routing | V10, Rust 2021.

const SEARCH_SECONDS: f64 = 4.05;
const POLISH_SECONDS: f64 = 4.38;
const REPAIR_SECONDS: f64 = 4.45;
use std::io::{self, Read};
use std::time::Instant;

struct Rng(u64);

impl Rng {
	fn next(&mut self) -> u64 {
		let mut x = self.0;
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		self.0 = x;
		x
	}
	fn index(&mut self, n: usize) -> usize {
		((self.next() as u128 * n as u128) >> 64) as usize
	}
	fn unit(&mut self) -> f64 {
		(self.next() >> 11) as f64 / 9007199254740992.0
	}
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Value {
	cost: i64,
	quality: i64, // Q + G, in thousandths
	risk: i64,    // E, in thousandths
}

#[derive(Clone)]
struct Problem {
	n: usize,
	budget: i64,
	base: Value,
	out: Vec<i64>,
	price: Vec<i64>,
	lo: Vec<usize>,
	hi: Vec<usize>,
	pred: Vec<Vec<usize>>,
	succ: Vec<Vec<usize>>,
	topo: Vec<usize>,
	edges: Vec<(i32, i32)>,
}

impl Problem {
	fn read() -> Self {
		let mut s = String::new();
		io::stdin().read_to_string(&mut s).unwrap();
		let mut it = s.split_ascii_whitespace();
		macro_rules! num {
			($t:ty) => {
				it.next().unwrap().parse::<$t>().unwrap()
			};
		}
		macro_rules! real {
			() => {
				(num!(f64) * 1000.0).round() as i32
			};
		}
		let n = num!(usize);
		let l0 = num!(i64);
		let budget = num!(i64);
		let mut base = Value::default();
		let mut out = vec![0; n];
		let mut price = vec![0; n];
		for i in 0..n {
			base.quality += real!() as i64;
			out[i] = num!(i64);
			price[i] = num!(i64);
			base.cost += l0 * price[i] + out[i] * num!(i64);
		}

		let mut edges = vec![(0, 0); (n + 1) * (n + 1)];
		for field in 0..2 {
			for row in edges.chunks_mut(n + 1).take(n) {
				for e in &mut row[..n] {
					if field == 0 {
						e.0 = real!();
					} else {
						e.1 = real!();
					}
				}
			}
		}
		let mut pred = vec![vec![]; n];
		let mut succ = vec![vec![]; n];
		for _ in 0..num!(usize) {
			let u = num!(usize) - 1;
			let v = num!(usize) - 1;
			pred[v].push(u);
			succ[u].push(v);
		}
		let mut lo = vec![0; n];
		let mut hi = vec![0; n];
		for i in 0..n {
			lo[i] = num!(usize) - 1;
			hi[i] = num!(usize) - 1;
		}
		let mut deg: Vec<_> = pred.iter().map(Vec::len).collect();
		let mut topo: Vec<_> = (0..n).filter(|&x| deg[x] == 0).collect();
		for i in 0..n {
			let u = topo[i];
			for &v in &succ[u] {
				lo[v] = lo[v].max(lo[u] + 1);
				deg[v] -= 1;
				if deg[v] == 0 {
					topo.push(v);
				}
			}
		}
		for &v in topo.iter().rev() {
			for &u in &pred[v] {
				hi[u] = hi[u].min(hi[v] - 1);
			}
		}
		Self { n, budget, base, out, price, lo, hi, pred, succ, topo, edges }
	}

	fn reciprocal(&self) -> bool {
		let n = self.n;
		let a = 2e-6 * (self.base.quality as f64 + 85000. * (n - 1) as f64);
		let link = |x, y| {
			let (g, r) = self.edge(x, y);
			g as f64 - a * r as f64
		};
		let (mut sum, mut sq, mut cross) = (0., 0., 0.);
		for x in 0..n {
			for y in 0..x {
				let (u, v) = (link(x, y), link(y, x));
				sum += u + v;
				sq += u * u + v * v;
				cross += 2. * u * v;
			}
		}
		let d = sum * sum / (n * (n - 1)) as f64;
		sq - d > 1. && cross - d > 0.25 * (sq - d)
	}
	fn free(&self) -> bool {
		(0..self.n).all(|x| self.lo[x] == 0 && self.hi[x] + 1 == self.n && self.pred[x].is_empty())
	}
	fn edge(&self, a: usize, b: usize) -> (i32, i32) {
		self.edges[a * (self.n + 1) + b]
	}
	fn eval(&self, order: &[usize]) -> Value {
		let mut val = self.base;
		let (mut tokens, mut last) = (0, self.n);
		for &x in order {
			let (g, r) = self.edge(last, x);
			val.quality += g as i64;
			val.risk += r as i64;
			val.cost += tokens * self.price[x];
			tokens += self.out[x];
			last = x;
		}
		val
	}
	// Log of the official score, omitting constants independent of the order.
	fn score(&self, v: Value) -> f64 {
		if v.quality == 0 {
			return -1e4;
		}
		(v.quality as f64).ln() - v.cost as f64 / self.budget as f64 - 0.000002 * v.risk as f64
	}
	fn legal(&self, order: &[usize]) -> bool {
		let mut done = vec![false; self.n];
		for (i, &x) in order.iter().enumerate() {
			if done[x] || i < self.lo[x] || i > self.hi[x] || self.pred[x].iter().any(|&p| !done[p]) {
				return false;
			}
			done[x] = true;
		}
		order.len() == self.n && self.eval(order).cost <= self.budget
	}
}

struct Best {
	order: Vec<usize>,
	val: Value,
	score: f64,
}

impl Best {
	fn consider(&mut self, p: &Problem, order: &[usize], val: Value) {
		let score = p.score(val);
		if self.order.is_empty()
			|| (self.val.cost > p.budget && val.cost < self.val.cost)
			|| (val.cost <= p.budget && (self.val.cost > p.budget || score > self.score || (score == self.score && val.cost < self.val.cost)))
		{
			self.order.clear();
			self.order.extend_from_slice(order);
			self.val = val;
			self.score = score;
		}
	}
}

fn enumerate(p: &Problem, order: &mut Vec<usize>, used: usize, tokens: i64, val: Value, best: &mut Best) {
	let k = order.len();
	if k == p.n {
		best.consider(p, order, val);
		return;
	}
	for x in 0..p.n {
		if used >> x & 1 != 0 || k < p.lo[x] || k > p.hi[x] || p.pred[x].iter().any(|&u| used >> u & 1 == 0) {
			continue;
		}
		let cost = val.cost + tokens * p.price[x];
		if cost > p.budget {
			continue;
		}
		let (g, r) = p.edge(*order.last().unwrap_or(&p.n), x);
		order.push(x);
		enumerate(p, order, used | (1 << x), tokens + p.out[x], Value { cost, quality: val.quality + g as i64, risk: val.risk + r as i64 }, best);
		order.pop();
	}
}

fn min_cost_window(p: &Problem, a: &mut [usize], start: usize, clock: Instant, stop: f64) {
	let m = a.len();
	let mut bit = vec![0usize; p.n];
	for (i, &x) in a.iter().enumerate() {
		bit[x] = 1 << i;
	}
	let mut need = vec![0usize; m];
	let mut allowed = vec![0usize; m];
	for (i, &x) in a.iter().enumerate() {
		for &u in &p.pred[x] {
			need[i] |= bit[u];
		}
		for k in p.lo[x].max(start)..=p.hi[x].min(start + m - 1) {
			allowed[k - start] |= 1 << i;
		}
	}
	let full = (1usize << m) - 1;
	let mut dp = vec![i64::MAX; full + 1];
	let mut last = vec![0u8; full + 1];
	let mut tokens = vec![0i32; full + 1];
	dp[0] = 0;
	for mask in 0..full {
		if mask % 2048 == 0 && clock.elapsed().as_secs_f64() >= stop {
			return;
		}
		if mask != 0 {
			tokens[mask] = tokens[mask & (mask - 1)] + p.out[a[mask.trailing_zeros() as usize]] as i32;
		}
		if dp[mask] == i64::MAX {
			continue;
		}
		let mut options = allowed[mask.count_ones() as usize] & !mask;
		while options != 0 {
			let i = options.trailing_zeros() as usize;
			options &= options - 1;
			if need[i] & !mask != 0 {
				continue;
			}
			let next = mask | (1 << i);
			let c = dp[mask] + tokens[mask] as i64 * p.price[a[i]];
			if c < dp[next] {
				dp[next] = c;
				last[next] = i as u8;
			}
		}
	}
	let old = a.to_vec();
	let mut mask = full;
	for x in a.iter_mut().rev() {
		let i = last[mask] as usize;
		*x = old[i];
		mask ^= 1 << i;
	}
}

// At a saturated deadline t all remaining slots through t must go to jobs due by t.
fn construct(p: &Problem, round: usize, rng: &mut Rng) -> Vec<usize> {
	let n = p.n;
	let rev = round % 2 == 1;
	let (before, after) = if rev { (&p.succ, &p.pred) } else { (&p.pred, &p.succ) };
	let mut left = p.lo.clone();
	let mut right = p.hi.clone();
	let mut count = vec![0usize; n];
	let mut deg: Vec<_> = before.iter().map(Vec::len).collect();
	let mut rank = vec![0.0f64; n];
	let mut ids: Vec<_> = (0..n).collect();
	ids.sort_unstable_by(|&x, &y| (p.out[x] * p.price[y]).cmp(&(p.out[y] * p.price[x])));
	if rev {
		ids.reverse();
	}
	for (j, &x) in ids.iter().enumerate() {
		if rev {
			left[x] = n - 1 - p.hi[x];
			right[x] = n - 1 - p.lo[x];
		}
		count[right[x]] += 1;
		rank[x] = j as f64 / n as f64;
	}
	let weight = if round < 2 { 0.0 } else { 0.35 + rng.unit() * 0.55 };
	for j in 0..n {
		let x = p.topo[if rev { j } else { n - 1 - j }];
		let next = after[x].iter().fold(rank[x], |r, &v| r.min(rank[v]));
		rank[x] += weight * (next - rank[x]);
	}
	let noise = if round < 4 { 0.0 } else { 0.18 * rng.unit() };
	let affinity = if round < 6 { 0.0 } else { 0.1 + rng.unit() * 1.4 };
	let mut order = Vec::with_capacity(n);
	let mut last = n;
	for k in 0..n {
		let mut end = k;
		let mut due = count[k];
		while due < end - k + 1 {
			end += 1;
			due += count[end];
		}
		let (mut pick, mut key) = (n, f64::INFINITY);
		for x in 0..n {
			if deg[x] != 0 || left[x] > k || right[x] > end {
				continue;
			}
			let (g, r) = if rev { p.edge(x, last) } else { p.edge(last, x) };
			let v = rank[x] + noise * rng.unit() - affinity * (g as f64 / 100000.0 - 0.0000025 * n as f64 * r as f64);
			if v < key {
				pick = x;
				key = v;
			}
		}
		deg[pick] = usize::MAX;
		count[right[pick]] -= 1;
		for &v in &after[pick] {
			deg[v] -= 1;
		}
		order.push(pick);
		last = pick;
	}
	if rev {
		order.reverse();
	}
	order
}

// Each unused pair pays its cheaper legal orientation until fixed by the prefix.
fn budget_beam(p: &Problem, clock: Instant) -> Option<Vec<usize>> {
	struct State {
		used: [u64; 8],
		lower: i64,
		extra: Vec<i64>,
		deg: Vec<usize>,
	}
	let n = p.n;
	let mut forced = vec![vec![false; n]; n];
	for &x in p.topo.iter().rev() {
		for &y in &p.succ[x] {
			forced[x][y] = true;
			for z in 0..n {
				if forced[y][z] {
					forced[x][z] = true;
				}
			}
		}
	}
	let mut lower = p.base.cost;
	let mut penalty = vec![vec![0i64; n]; n];
	let mut extra = vec![0i64; n];
	for x in 0..n {
		for y in 0..x {
			let xy = p.out[x] * p.price[y];
			let yx = p.out[y] * p.price[x];
			let base = if forced[x][y] || p.hi[x] <= p.lo[y] {
				xy
			} else if forced[y][x] || p.hi[y] <= p.lo[x] {
				yx
			} else {
				xy.min(yx)
			};
			lower += base;
			penalty[y][x] = (xy - base).max(0);
			penalty[x][y] = (yx - base).max(0);
			extra[x] += penalty[y][x];
			extra[y] += penalty[x][y];
		}
	}
	let mut layer = vec![State { used: [0; 8], lower, extra, deg: p.pred.iter().map(Vec::len).collect() }];
	let width = (6_000_000 / (n * n)).clamp(40, 3000);
	let mut history = Vec::with_capacity(n);
	let mut choices = Vec::new();
	let mut count = vec![0usize; n];
	for k in 0..n {
		if clock.elapsed().as_secs_f64() > 0.80 {
			return None;
		}
		choices.clear();
		for (i, s) in layer.iter().enumerate() {
			if i % 32 == 0 && clock.elapsed().as_secs_f64() >= 0.80 {
				return None;
			}
			count.fill(0);
			for x in 0..n {
				if s.deg[x] != usize::MAX {
					count[p.hi[x]] += 1;
				}
			}
			let mut t = k;
			let mut due = count[k];
			while due < t - k + 1 {
				t += 1;
				due += count[t];
			}
			for x in 0..n {
				if s.deg[x] == 0 && p.lo[x] <= k && p.hi[x] <= t {
					let bound = s.lower + s.extra[x];
					if bound <= p.budget {
						choices.push((bound, i, x));
					}
				}
			}
		}
		if choices.is_empty() {
			return None;
		}
		choices.sort_unstable();
		let mut next = Vec::new();
		let mut parents = Vec::new();
		let mut seen = std::collections::HashSet::new();
		for &(bound, i, x) in &choices {
			let s = &layer[i];
			let mut used = s.used;
			used[x / 64] |= 1 << (x % 64);
			if !seen.insert(used) {
				continue;
			}
			let mut deg = s.deg.clone();
			deg[x] = usize::MAX;
			for &y in &p.succ[x] {
				deg[y] -= 1;
			}
			let extra = s.extra.iter().zip(&penalty[x]).map(|(a, b)| a - b).collect();
			next.push(State { used, lower: bound, extra, deg });
			parents.push((i, x));
			if next.len() == width {
				break;
			}
		}
		history.push(parents);
		layer = next;
	}
	let mut route = Vec::with_capacity(n);
	let mut i = 0;
	for parents in history.iter().rev() {
		let (prev, x) = parents[i];
		route.push(x);
		i = prev;
	}
	route.reverse();
	Some(route)
}

#[derive(Clone, Copy)]
struct Edit {
	a: usize,
	b: usize,
	c: usize,
	d: usize,
}

struct Route {
	order: Vec<usize>,
	pos: Vec<usize>,
	sums: Vec<(i64, i64)>,
	val: Value,
}

impl Route {
	fn new(p: &Problem, order: Vec<usize>) -> Self {
		let val = p.eval(&order);
		let mut s = Self { order, pos: vec![0; p.n], sums: vec![(0, 0); p.n + 1], val };
		s.refresh(p, 0, p.n);
		s
	}
	fn refresh(&mut self, p: &Problem, a: usize, d: usize) {
		let (mut o, mut w) = self.sums[a];
		for i in a..d {
			let x = self.order[i];
			self.pos[x] = i;
			o += p.out[x];
			w += p.price[x];
			self.sums[i + 1] = (o, w);
		}
	}
	// A M C -> C M A. Cross terms for M cancel in the determinant.
	fn price_delta(&self, Edit { a, b, c, d }: Edit) -> i64 {
		let f = &self.sums;
		(f[d].0 - f[b].0) * (f[c].1 - f[a].1) - (f[d].1 - f[b].1) * (f[c].0 - f[a].0)
	}
	fn value_after(&self, p: &Problem, e: Edit) -> Value {
		let Edit { a, b, c, d } = e;
		let q = &self.order;
		let mut v = self.val;
		v.cost += self.price_delta(e);
		let l = if a == 0 { p.n } else { q[a - 1] };
		let r = if d == p.n { p.n } else { q[d] };
		let mut replace = |u, x, y, z| {
			let (g0, r0) = p.edge(u, x);
			let (g1, r1) = p.edge(y, z);
			v.quality += (g1 - g0) as i64;
			v.risk += (r1 - r0) as i64;
		};
		replace(l, q[a], l, q[c]);
		replace(q[d - 1], r, q[b - 1], r);
		if b == c {
			replace(q[b - 1], q[c], q[d - 1], q[a]);
		} else {
			replace(q[b - 1], q[b], q[d - 1], q[b]);
			replace(q[c - 1], q[c], q[c - 1], q[a]);
		}
		v
	}
	fn allowed(&self, p: &Problem, e: Edit) -> bool {
		let Edit { a, b, c, d } = e;
		let q = &self.order;
		for i in a..b {
			let x = q[i];
			if p.hi[x] < i + d - b {
				return false;
			}
			if b != c || b - a <= d - c {
				if p.succ[x].iter().any(|&y| self.pos[y] >= b && self.pos[y] < d) {
					return false;
				}
			}
		}
		for i in c..d {
			let x = q[i];
			if p.lo[x] > i - c + a {
				return false;
			}
			if b != c || b - a > d - c {
				if p.pred[x].iter().any(|&y| self.pos[y] >= a && self.pos[y] < c) {
					return false;
				}
			}
		}
		let left = a + (d - c);
		if left < b {
			for i in b..c {
				if p.lo[q[i]] > i - b + left {
					return false;
				}
			}
		} else if left > b {
			for i in b..c {
				if p.hi[q[i]] < i - b + left {
					return false;
				}
			}
		}
		true
	}
	fn apply(&mut self, p: &Problem, e: Edit, v: Value) {
		let Edit { a, b, c, d } = e;
		if b - a == d - c {
			for i in 0..b - a {
				self.order.swap(a + i, c + i);
			}
		} else {
			self.order[a..d].rotate_left(b - a);
			if b != c {
				self.order[a..a + d - b].rotate_right(d - c);
			}
		}
		self.refresh(p, a, d);
		self.val = v;
		debug_assert_eq!(self.val, p.eval(&self.order));
	}
}

fn locked(p: &Problem, best: &Best) -> bool {
	if best.val.cost > p.budget {
		return false;
	}
	let slack = p.budget - best.val.cost;
	best.order.windows(2).all(|w| {
		let (x, y) = (w[0], w[1]);
		p.out[y] * p.price[x] - p.out[x] * p.price[y] > slack
	})
}

// Hungarian cycle cover with a dummy endpoint, followed by least-loss splicing.
fn assignment_seed(p: &Problem, best: &mut Best, clock: Instant, stop: f64) {
	let n = p.n;
	if !p.free() {
		return;
	}
	let mut rank = vec![0.0; n];
	let mut ids: Vec<_> = (0..n).collect();
	ids.sort_unstable_by(|&x, &y| (p.out[x] * p.price[y]).cmp(&(p.out[y] * p.price[x])));
	let constant = ids.windows(2).all(|a| p.out[a[0]] * p.price[a[1]] == p.out[a[1]] * p.price[a[0]]);
	for (i, &x) in ids.iter().enumerate() {
		rank[x] = i as f64 / n as f64;
	}
	let m = n + 1;
	let mut quality = p.base.quality as f64 + (n - 1) as f64 * 94000.0;
	for round in 0..2 {
		if clock.elapsed().as_secs_f64() >= stop {
			return;
		}
		let mut cost = vec![0i64; m * m];
		for x in 0..m {
			for y in 0..m {
				if x == y {
					cost[x * m + y] = 1_000_000_000;
					continue;
				}
				let (g, r) = p.edge(x, y);
				let local = if x == n || y == n || constant {
					0.0
				} else {
					let gap = rank[x] - rank[y];
					let k = if round == 0 { 600000.0 } else { 1800000.0 };
					gap * gap * k
				};
				cost[x * m + y] = (local + quality * 0.000002 * r as f64 - g as f64).round() as i64;
			}
		}

		let mut u = vec![0i64; m];
		let mut v = vec![0i64; m + 1];
		let mut mate = vec![m; m + 1];
		let mut via = vec![m; m];
		let mut dist = vec![0i64; m];
		let mut used = vec![false; m + 1];
		for i in 0..m {
			if i % 8 == 0 && clock.elapsed().as_secs_f64() >= stop {
				return;
			}
			mate[m] = i;
			let mut j = m;
			dist.fill(i64::MAX);
			used.fill(false);
			loop {
				used[j] = true;
				let x = mate[j];
				let mut next = m;
				let mut shift = i64::MAX;
				for y in 0..m {
					if used[y] {
						continue;
					}
					let z = cost[x * m + y] - u[x] - v[y];
					if z < dist[y] {
						dist[y] = z;
						via[y] = j;
					}
					if dist[y] < shift {
						shift = dist[y];
						next = y;
					}
				}
				for y in 0..=m {
					if used[y] {
						u[mate[y]] += shift;
						v[y] -= shift;
					} else {
						dist[y] -= shift;
					}
				}
				j = next;
				if mate[j] == m {
					break;
				}
			}
			while j != m {
				let k = via[j];
				mate[j] = mate[k];
				j = k;
			}
		}
		let mut to = vec![m; m];
		for y in 0..m {
			to[mate[y]] = y;
		}
		let mut group = vec![m; m];
		for x in 0..m {
			let mut y = x;
			while group[y] == m {
				group[y] = x;
				y = to[y];
			}
		}
		while group.iter().any(|&z| z != group[0]) {
			if clock.elapsed().as_secs_f64() >= stop {
				return;
			}
			let mut pick = (i64::MAX, 0, 0);
			for x in 0..m {
				for y in 0..x {
					if group[x] == group[y] {
						continue;
					}
					let delta = cost[x * m + to[y]] + cost[y * m + to[x]] - cost[x * m + to[x]] - cost[y * m + to[y]];
					if delta < pick.0 {
						pick = (delta, x, y);
					}
				}
			}
			let (_, x, y) = pick;
			to.swap(x, y);
			let (a, b) = (group[x], group[y]);
			for z in &mut group {
				if *z == b {
					*z = a;
				}
			}
		}
		let mut q = Vec::with_capacity(n);
		let mut x = to[n];
		while x != n {
			q.push(x);
			x = to[x];
		}
		let val = p.eval(&q);
		if p.legal(&q) {
			best.consider(p, &q, val);
		}
		quality = val.quality.max(1) as f64;
	}
}

// Prune impossible links by transitive precedence and position intervals.
fn neighbors(p: &Problem) -> Vec<Vec<usize>> {
	let n = p.n;
	let mut reach = vec![[0u64; 8]; n];
	let mut back = vec![[0u64; 8]; n];
	for &x in p.topo.iter().rev() {
		for &y in &p.succ[x] {
			reach[x][y / 64] |= 1u64 << (y % 64);
			for k in 0..8 {
				reach[x][k] |= reach[y][k];
			}
		}
	}
	for x in 0..n {
		for y in 0..n {
			if reach[x][y / 64] >> (y % 64) & 1 != 0 {
				back[y][x / 64] |= 1 << (x % 64);
			}
		}
	}
	let w = 0.000002 * (p.base.quality as f64 + 85000.0 * (n - 1) as f64);
	let mut idx: Vec<_> = (0..n).collect();
	idx.sort_unstable_by(|&x, &y| (p.out[x] * p.price[y]).cmp(&(p.out[y] * p.price[x])));

	let mut rank = vec![0usize; n];
	let mut os = vec![0i64; n + 1];
	let mut ws = vec![0i64; n + 1];
	for (i, &x) in idx.iter().enumerate() {
		rank[x] = i;
		os[i + 1] = os[i] + p.out[x];
		ws[i + 1] = ws[i] + p.price[x];
	}
	let strength = if p.pred.iter().all(|x| x.is_empty()) { 0.24 } else { 0.0 };
	let k = strength * (p.base.quality as f64 + 85000.0 * (n - 1) as f64) / p.budget as f64;
	(0..n)
		.map(|x| {
			let mut row: Vec<_> = (0..n)
				.filter(|&y| {
					x != y
						&& p.lo[x] < p.hi[y]
						&& p.hi[x] + 1 >= p.lo[y]
						&& reach[y][x / 64] >> (x % 64) & 1 == 0
						&& (0..8).all(|k| reach[x][k] & back[y][k] == 0)
				})
				.collect();
			let key = |&y: &usize| {
				let (g, r) = p.edge(x, y);
				let a = rank[x].min(rank[y]) + 1;
				let b = rank[x].max(rank[y]);
				let o = os[b] - os[a];
				let z = ws[b] - ws[a];
				let cost = (o * p.price[x] - z * p.out[x]).abs().min((o * p.price[y] - z * p.out[y]).abs());
				(w * r as f64 - g as f64 + k * cost as f64).round() as i64
			};
			if row.len() > 24 {
				row.select_nth_unstable_by_key(24, key);
				row.truncate(24);
			}
			row.sort_unstable_by_key(key);
			row
		})
		.collect()
}

// Reconnect an odd number of directed links, rejecting subtours before committing.

struct Chain<'a> {
	p: &'a Problem,
	near: &'a [Vec<usize>],
	route: Route,
	cuts: [usize; 10],
	scratch: Vec<usize>,
	clock: Instant,
	end: f64,
	nodes: usize,
	bounded: bool,
	radius: usize,
}

impl Chain<'_> {
	fn close(&mut self, len: usize, gain: i64, risk: i64) -> bool {
		let p = self.p;
		let s = &self.route;
		let mut low = p.n;
		let mut high = 0;
		let mut at = 0;
		for i in 0..len {
			if self.cuts[i] < low {
				low = self.cuts[i];
				at = i;
			}
			high = high.max(self.cuts[i]);
		}
		let mut dest = low;
		let mut tokens = s.sums[low].0;
		let mut change = 0i64;
		let mut seg = [(0usize, 0usize); 9];
		for slot in &mut seg[..len - 1] {
			let x = self.cuts[if at + 1 < len { at + 1 } else { 0 }];
			if x == high {
				return false;
			}
			let mut y = high + 1;
			for z in 0..len {
				if self.cuts[z] > x && self.cuts[z] < y {
					y = self.cuts[z];
					at = z;
				}
			}
			if dest < p.lo[s.order[x]] || dest > p.hi[s.order[x]] || dest + y - x > high {
				return false;
			}
			let last = dest + y - x - 1;
			if last < p.lo[s.order[y - 1]] || last > p.hi[s.order[y - 1]] {
				return false;
			}
			change += (tokens - s.sums[x].0) * (s.sums[y].1 - s.sums[x].1);
			tokens += s.sums[y].0 - s.sums[x].0;
			*slot = (x, y);
			dest += y - x;
		}
		if dest != high || self.cuts[(at + 1) % len] != high {
			return false;
		}
		let val = Value { cost: s.val.cost + change, quality: s.val.quality + gain, risk: s.val.risk + risk };
		if val.cost > p.budget || p.score(val) <= p.score(s.val) + 1e-13 {
			return false;
		}
		let mut k = low;
		for &(x, y) in &seg[..len - 1] {
			self.scratch[k..k + y - x].copy_from_slice(&s.order[x..y]);
			k += y - x;
		}
		self.scratch[..low].copy_from_slice(&s.order[..low]);
		self.scratch[high..].copy_from_slice(&s.order[high..]);
		if !p.legal(&self.scratch) {
			return false;
		}
		debug_assert_eq!(p.eval(&self.scratch), val);
		std::mem::swap(&mut self.route.order, &mut self.scratch);
		self.route.refresh(p, low, high);
		self.route.val = val;
		true
	}
	fn extend(&mut self, k: usize, gain: i64, risk: i64, allowance: f64) -> bool {
		let p = self.p;
		self.nodes += 1;
		if self.nodes % 256 == 0 && self.clock.elapsed().as_secs_f64() >= self.end {
			self.nodes = usize::MAX;
			return false;
		}
		let t = self.cuts[k - 1];
		let tail = if t == 0 { p.n } else { self.route.order[t - 1] };
		let scale = self.route.val.quality.max(1) as f64;
		let alpha = scale * 0.000002;
		let first = self.cuts[0];
		if k >= 3 && k % 2 == 1 {
			let target = if first == p.n { p.n } else { self.route.order[first] };
			let orig = if first == 0 { p.n } else { self.route.order[first - 1] };
			let (g, r) = p.edge(tail, target);
			let (a, b) = p.edge(orig, target);
			let dg = gain + (g - a) as i64;
			let dr = risk + (r - b) as i64;
			if dg as f64 - alpha * dr as f64 > -allowance && self.close(k, dg, dr) {
				return true;
			}
		}
		if k == 9 || tail == p.n {
			return false;
		}
		let row = &self.near[tail];
		let count = match k {
			1 => 12,
			2 => 7,
			3..=4 if self.bounded => 5,
			3..=4 => 4,
			_ => 2,
		};
		for &y in row.iter().take(count) {
			let cut = self.route.pos[y];
			if cut == 0 || cut.abs_diff(first) > self.radius || self.cuts[..k].contains(&cut) {
				continue;
			}
			let (g, r) = p.edge(tail, y);
			let (a, b) = p.edge(self.route.order[cut - 1], y);
			let dg = gain + (g - a) as i64;
			let dr = risk + (r - b) as i64;
			if (dg as f64) - alpha * (dr as f64) < -allowance {
				continue;
			}
			self.cuts[k] = cut;
			if self.extend(k + 1, dg, dr, allowance) {
				return true;
			}
			if self.nodes >= if self.bounded { 650 } else { 450 } {
				break;
			}
		}
		false
	}
}

fn chains(p: &Problem, best: &mut Best, near: &[Vec<usize>], rng: &mut Rng, clock: Instant, end: f64) {
	let n = p.n;
	let bounded = !p.free();
	let mut c = Chain { p, near, route: Route::new(p, best.order.clone()), cuts: [0; 10], scratch: vec![0; n], clock, end, nodes: 0, bounded, radius: n };
	let mut starts: Vec<_> = (1..=n).collect();
	let mut sweep = 0;
	while clock.elapsed().as_secs_f64() < end {
		let allowance = if bounded { [5000., 12500., 28000.] } else { [2900., 8900., 17300.] }[sweep];
		c.radius = match (bounded, sweep) {
			(true, 1) => 14,
			(true, _) => 35,
			(false, 1) => 48,
			_ => n,
		};
		for i in 0..n {
			if clock.elapsed().as_secs_f64() >= end {
				break;
			}
			starts.swap(i, i + rng.index(n - i));
			c.cuts[0] = starts[i];
			c.nodes = 0;
			c.extend(1, 0, 0, allowance);
		}
		sweep += 1;
		if sweep == 3 {
			break;
		}
	}
	best.consider(p, &c.route.order, c.route.val);
}

fn propose(s: &Route, near: &[Vec<usize>], rng: &mut Rng) -> Option<Edit> {
	let n = s.order.len();
	let i = rng.index(n);
	let mode = rng.index(15);
	let j = if mode < 5 {
		let row = &near[s.order[i]];
		if row.is_empty() {
			return None;
		}
		let limit = 1 + rng.index(row.len());
		let j = s.pos[row[rng.index(limit)]];
		let x = i + 1;
		if j == x {
			return None;
		}
		if mode == 0 && x < n {
			let (a, z) = (x.min(j), x.max(j));
			return Some(Edit { a, b: a + 1, c: z, d: z + 1 });
		}
		if mode <= 3 && j > 0 {
			let row2 = &near[s.order[j - 1]];
			if !row2.is_empty() {
				let limit = 1 + rng.index(row2.len());
				let z = s.pos[row2[rng.index(limit)]];
				let cuts = if x < j && j < z {
					(x, j, z)
				} else if j < z && z < x {
					(j, z, x)
				} else if z < x && x < j {
					(z, x, j)
				} else {
					(0, 0, 0)
				};
				let (a, b, d) = cuts;
				if d > 0 {
					return Some(Edit { a, b, c: b, d });
				}
			}
		}
		let size = if mode == 4 {
			1
		} else if mode == 3 {
			1 + rng.index(18)
		} else {
			1 + rng.index(6)
		};
		if j > x {
			if rng.index(2) == 0 {
				let a = x.saturating_sub(size);
				return Some(Edit { a, b: x, c: x, d: j });
			}
			return Some(Edit { a: x, b: j, c: j, d: (j + size).min(n) });
		}
		let count = (x - j - 1).min(size);
		let b = if rng.index(2) == 0 { j + count } else { x - count };
		return Some(Edit { a: j, b, c: b, d: x });
	} else if mode < 11 {
		let rad = [4, 12, 22, 42, 65, 110][mode - 5];
		let lo = i.saturating_sub(rad);
		lo + rng.index(n.min(i + rad + 1) - lo)
	} else {
		rng.index(n)
	};
	if i == j {
		return None;
	}
	let (a, d) = (i.min(j), i.max(j) + 1);
	let span = d - a;
	let e = match rng.index(10) {
		0..=1 => Edit { a, b: a + 1, c: d - 1, d },
		2..=3 => {
			let len = 1 + rng.index((span / 2).min(6));
			let other = if rng.index(2) == 0 { len } else { 1 + rng.index((span - len).min(6)) };
			Edit { a, b: a + len, c: d - other, d }
		}
		_ => {
			let len = match rng.index(4) {
				0 => 1 + rng.index(span - 1),
				1 => 1 + rng.index((span - 1).min(6)),
				_ => 1,
			};
			let cut = if i < j { a + len } else { d - len };
			Edit { a, b: cut, c: cut, d }
		}
	};
	Some(e)
}

fn fragment_edit(p: &Problem, s: &Route, rng: &mut Rng) -> Option<Edit> {
	let n = p.n;
	let weight = 0.000002 * s.val.quality as f64;
	let value = |i: usize| {
		if i == 0 || i == n {
			return 65000.0 - weight * 240.0;
		}
		let (g, r) = p.edge(s.order[i - 1], s.order[i]);
		g as f64 - weight * r as f64
	};
	let range = [12, 24, 48, 96, n][rng.index(5)].min(n);
	let lo = rng.index(n + 1 - range);
	let rounds = 2 + rng.index(3);
	let mut cuts = [0; 3];
	for x in &mut cuts {
		*x = lo + rng.index(range + 1);
		let mut low = value(*x);
		for _ in 1..rounds {
			let j = lo + rng.index(range + 1);
			let v = value(j);
			if v < low {
				*x = j;
				low = v;
			}
		}
	}
	cuts.sort_unstable();
	let [a, b, d] = cuts;
	if a == b || b == d {
		return None;
	}
	Some(Edit { a, b, c: b, d })
}

// Anneal on cost during repair, otherwise keep every state within budget.
fn anneal(p: &Problem, best: &mut Best, near: &[Vec<usize>], rng: &mut Rng, clock: Instant, end: f64, heat: f64) {
	let repair = best.val.cost > p.budget;
	let mut s = Route::new(p, best.order.clone());
	let mut score = best.score;
	let mut exp_table = [0.0; 4096];
	for (i, x) in exp_table.iter_mut().enumerate() {
		*x = -((i as f64 + 0.5) / 4096.0).ln();
	}
	let inv_budget = 1.0 / p.budget as f64;
	let mut inv_quality = 1.0 / s.val.quality.max(1) as f64;
	let start = clock.elapsed().as_secs_f64();
	let scale = if repair { (s.val.cost - p.base.cost).max(1) as f64 / (p.n * p.n) as f64 * 1.8 } else { 0.135 / p.n as f64 };
	let unrestricted = p.free();
	let mut adjust = 1.0f64;
	let mut downhill = 0usize;
	let mut explored = 0usize;
	loop {
		let now = clock.elapsed().as_secs_f64();
		if now >= end {
			break;
		}
		let t = (now - start) / (end - start);
		let temp = if repair { scale * heat * (-5.8 * t).exp() } else { scale * heat * adjust * (if unrestricted { -2.30 * t } else { -2.55 * t }).exp() };
		if !repair && explored >= 32768 {
			let rate = downhill as f64 / explored as f64;
			let target = if unrestricted { 0.002 * (1.0 - t).powi(3) + 0.000009 } else { 0.004 * (1.0 - t).powi(2) + 0.00001 };
			if rate < target * 0.5 {
				adjust = (adjust * 1.045).min(2.0);
			} else if rate > target * 1.6 {
				adjust = (adjust * 0.94).max(0.14);
			}
			downhill = 0;
			explored = 0;
		}
		explored += 2048;
		for _ in 0..2048 {
			let proposal = if !repair && rng.index(if unrestricted { 5 } else { 10 }) == 0 { fragment_edit(p, &s, rng) } else { propose(&s, near, rng) };
			let e = match proposal {
				Some(e) => e,
				None => continue,
			};
			if p.hi[s.order[e.a]] < e.a + e.d - e.b || p.lo[s.order[e.c]] > e.a {
				continue;
			}
			let v = s.value_after(p, e);
			if !repair && v.cost > p.budget {
				continue;
			}
			let noise = temp * exp_table[rng.index(4096)];
			if !repair && s.val.quality > 0 {
				let upper =
					(v.quality - s.val.quality) as f64 * inv_quality - (v.cost - s.val.cost) as f64 * inv_budget - (v.risk - s.val.risk) as f64 * 0.000002;
				if upper < -noise {
					continue;
				}
			}
			let next = if repair { 0.0 } else { p.score(v) };
			let delta = if repair { (s.val.cost - v.cost) as f64 } else { next - score };
			if delta < -noise {
				continue;
			}
			if !s.allowed(p, e) {
				continue;
			}
			if delta < 0.0 {
				downhill += 1;
			}
			s.apply(p, e, v);
			score = next;
			inv_quality = 1.0 / v.quality.max(1) as f64;
			if repair || next >= best.score {
				best.consider(p, &s.order, v);
				if repair && v.cost <= p.budget {
					return;
				}
			}
		}
	}
}

fn live_links(p: &Problem, best: &Best, round: usize, rng: &mut Rng) -> Vec<Vec<usize>> {
	let n = p.n;
	let s = Route::new(p, best.order.clone());
	let q = best.val.quality.max(1) as f64;
	let alpha = q * 0.000002;
	let tax = q / p.budget as f64 * [0.3, 0.75, 0.16, 0.5][round % 4];
	let rebate = [0.86, 0.55, 0.98, 0.7][round % 4];
	let (jitter, span) = if p.free() { ([0., 7900., 5300., 9000.], [35, 22, 55, 75]) } else { ([0., 15500., 7300., 18000.], [20, 11, 30, 46]) };
	let noise = jitter[round % 4];
	let radius = span[round % 4].min(n);
	let mut near = vec![Vec::new(); n];
	let mut order = Vec::with_capacity(n);
	let mut incoming = vec![0.; n];
	for j in 1..n {
		let (g, r) = p.edge(s.order[j - 1], s.order[j]);
		incoming[j] = g as f64 - alpha * r as f64;
	}
	for i in 0..n {
		let x = s.order[i];
		let u = i + 1;
		order.clear();
		for j in u.saturating_sub(radius).max(1)..n.min(u + radius + 1) {
			let y = s.order[j];
			if i == j || u == j || p.lo[x] >= p.hi[y] || p.hi[x] + 1 < p.lo[y] || p.pred[x].contains(&y) {
				continue;
			}
			let a = u.min(j);
			let b = u.max(j);
			let o = s.sums[b].0 - s.sums[a].0;
			let w = s.sums[b].1 - s.sums[a].1;
			let mut dx = o * p.price[x] - w * p.out[x];
			let mut dy = w * p.out[y] - o * p.price[y];
			if j < u {
				dx = -dx;
				dy = -dy;
			}
			let extra = (dx.min(dy) as f64 * tax).clamp(-12500., 70000.);
			let (g, r) = p.edge(x, y);
			let merit = g as f64 - alpha * r as f64 - rebate * incoming[j] - extra + noise * rng.unit();
			order.push((-(merit.round() as i64), y));
		}
		if order.len() > 18 {
			order.select_nth_unstable(18);
			order.truncate(18);
		}
		order.sort_unstable();
		near[x].extend(order.iter().map(|z| z.1));
	}
	near
}

// Bit zero is t-radius. Keep one prefix per (used set, last job) for the linearized objective.
fn frontier(p: &Problem, best: &mut Best, radius: usize, tax: f64, clock: Instant, end: f64) -> Option<Value> {
	#[derive(Copy, Clone)]
	struct Entry {
		mask: u64,
		last: usize,
		score: f64,
		id: u32,
	}
	let n = p.n;
	let a = &best.order;
	let mut pos = vec![0; n];
	let mut pref = vec![0; n + 1];
	for (i, &x) in a.iter().enumerate() {
		pos[x] = i;
		pref[i + 1] = pref[i] + p.out[x];
	}
	let repair_cost = best.val.cost > p.budget;
	let quality = best.val.quality.max(1) as f64;
	let cost = if repair_cost { 1. } else { tax * quality / p.budget as f64 };
	let mut layer = vec![Entry { mask: (1 << radius) - 1, last: n, score: 0., id: 0 }];
	let mut next = Vec::new();
	let mut history = Vec::<(u32, u16)>::new();
	let mut labels = [0usize; 63];
	let mut need = [0u64; 63];
	let mut count = 0;
	for t in 0..n {
		if clock.elapsed().as_secs_f64() >= end {
			return None;
		}
		next.clear();
		let mut opts = 0u64;
		let mut due = 1u64;
		let low = t.saturating_sub(radius);
		let high = n.min(t + radius + 1);
		for i in low..high {
			let x = a[i];
			let j = i + radius - t;
			labels[j] = x;
			if p.hi[x] <= t {
				due |= 1 << j;
			}
			if p.lo[x] > t || p.hi[x] < t {
				continue;
			}
			need[j] = 0;
			for &u in &p.pred[x] {
				if pos[u] >= low {
					need[j] |= 1 << (pos[u] + radius - t);
				}
			}
			opts |= 1 << j;
		}
		let mut s = 0;
		while s < layer.len() {
			let mask = layer[s].mask;
			let b = s;
			s += 1;
			while s < layer.len() && layer[s].mask == mask {
				s += 1;
			}
			let forced = due & !mask;
			if forced.count_ones() > 1 {
				continue;
			}
			let mut candidates = if forced == 0 { opts & !mask } else { opts & forced };
			if candidates == 0 {
				continue;
			}
			let mut amount = pref[low];
			let mut used = mask & (u64::MAX << (low + radius - t));
			while used != 0 {
				let j = used.trailing_zeros() as usize;
				used &= used - 1;
				amount += p.out[labels[j]];
			}
			while candidates != 0 {
				let j = candidates.trailing_zeros() as usize;
				candidates &= candidates - 1;
				if need[j] & !mask != 0 {
					continue;
				}
				let x = labels[j];
				let mut v = f64::NEG_INFINITY;
				let mut id = 0;
				for z in &layer[b..s] {
					let (g, r) = p.edge(z.last, x);
					let merit = if repair_cost { z.score } else { z.score + g as f64 - quality * 0.000002 * r as f64 };
					if merit > v {
						v = merit;
						id = z.id;
					}
				}
				let score = v - cost * (amount * p.price[x]) as f64;
				let at = history.len() as u32;
				history.push((id, x as u16));
				next.push(Entry { mask: (mask | (1 << j)) >> 1, last: x, score, id: at });
				count += 1;
				if count & 16383 == 0 && (clock.elapsed().as_secs_f64() >= end || next.len() >= 220000 || count >= 7500000) {
					return None;
				}
			}
		}
		next.sort_unstable_by_key(|e| e.mask);
		std::mem::swap(&mut next, &mut layer);
	}
	let mut top = f64::NEG_INFINITY;
	let mut val = None;
	let mut route = vec![0; n];
	for state in &layer {
		let mut id = state.id;
		for x in route.iter_mut().rev() {
			let (prev, v) = history[id as usize];
			id = prev;
			*x = v as usize;
		}
		let v = p.eval(&route);
		if state.score > top {
			top = state.score;
			val = Some(v);
		}
		if (repair_cost && v.cost < best.val.cost) || (v.cost <= p.budget && p.score(v) > best.score && p.legal(&route)) {
			best.consider(p, &route, v);
		}
	}
	val
}

// Matching prefix sets imply equal token counts. Keep the better path per last job.
fn splice(p: &Problem, s: &Route, other: &[usize], q: f64, child: &mut [usize]) -> Value {
	let mut back = [[0u8; 2]; 512];
	let mut prev = [p.n; 2];
	let mut value = [0.; 2];
	let mut high = 0;
	let mut amount = 0;
	let link = |x, y| {
		let (g, r) = p.edge(x, y);
		g as f64 - q * 0.000002 * r as f64
	};
	let rate = q / p.budget as f64;
	for i in 0..p.n {
		let jobs = [s.order[i], other[i]];
		let tokens = [s.sums[i].0, amount];
		let mut next = value;
		for j in 0..2 {
			let x = jobs[j];
			let mut merit = value[j] + link(prev[j], x);
			let mut from = j;
			if high <= i {
				let alt = value[1 - j] + link(prev[1 - j], x);
				if alt > merit {
					merit = alt;
					from = 1 - j;
				}
			}
			next[j] = merit - rate * (tokens[j] * p.price[x]) as f64;
			back[i][j] = from as u8;
		}
		prev = jobs;
		value = next;
		amount += p.out[other[i]];
		high = high.max(1 + s.pos[other[i]]);
	}
	let mut k = usize::from(value[1] > value[0]);
	for i in (0..p.n).rev() {
		child[i] = if k == 0 { s.order[i] } else { other[i] };
		k = back[i][k] as usize;
	}
	p.eval(child)
}

// Gumbel heat bath over insertion gaps. LOCAL selects overlapping windows.
fn mix<const LOCAL: bool>(p: &Problem, best: &mut Best, near: &[Vec<usize>], rng: &mut Rng, clock: Instant, end: f64, heat: f64) {
	let n = p.n;
	let mut s = Route::new(p, best.order.clone());
	let mut noise = [0.0; 8192];
	for (i, v) in noise.iter_mut().enumerate() {
		*v = -(-((i as f64 + 0.5) / 8192.).ln()).ln();
	}
	// Use a shuffled table so adjacent gaps get distinct quantiles.
	let mut cuts = vec![0f32; n + 1];
	let mut trans = vec![0f32; p.edges.len()];
	let mut sample = [0f32; 8192 + 512];
	for i in 1..8192 {
		let j = rng.index(i + 1);
		noise.swap(i, j);
	}
	let mut edge = vec![0.0f32; p.edges.len()];
	let mut ref_q = 0.0f64;
	let start = clock.elapsed().as_secs_f64();
	let mut adjust = 1.0f64;
	let mut round = 0;
	let mut moved = 0;
	let mut prev_link = vec![n; n];
	let mut turnover = 0.22;
	let mut child = vec![0; n];
	let mut archive = best.order.clone();
	let mut total = 0;

	let mut penalty = 4.0f64;
	let mut over = 0;
	let mut width = n;
	let mut begin = 0;
	let mut stop = n;
	let mut prev_t = 0.0;
	let mut cycle = 0;
	let mut seed = 0;
	let mut amp = 1.0;
	let mut cur = 0;
	let narrow = p.hi.iter().zip(&p.lo).map(|(a, b)| a - b).sum::<usize>() < n * 26;
	let free = p.free();
	let coupled = !LOCAL && !free && p.reciprocal();
	let symmetric = (0..n).all(|i| (0..i).all(|j| p.edge(i, j) == p.edge(j, i)));
	let gated = (0..n).filter(|&x| p.lo[x] == p.hi[x]).count() * 30 >= n;
	loop {
		let now = clock.elapsed().as_secs_f64();
		if now >= end {
			break;
		}
		let time = (now - start) / (end - start);
		if LOCAL && (round == 0 || round >= cur) {
			if cycle > 0 {
				s.order[begin..stop].copy_from_slice(&best.order[begin..stop]);
				s.refresh(p, begin, stop);
				s.val = best.val;
			}
			width = [21, 36, 48, 72, 28, 95][cycle % 6].min(n);
			begin = if cycle % 2 == 0 { rng.index(n + 1 - width) } else { seed.min(n - width) };
			seed = (begin + width * 2 / 3) % n;
			stop = begin + width;
			prev_t = round as f64;
			cur = round + 6 + width / 2;
			amp = 0.6 + rng.unit() * 0.8;
			cycle += 1;
		}
		let t = if LOCAL { (round as f64 - prev_t) / (cur as f64 - prev_t) } else { time };
		let q = s.val.quality.max(n as i64 * 1000) as f64;
		if (q - ref_q).abs() > (if LOCAL { 0.04 } else { 0.009 }) * q {
			ref_q = q;
			for (z, &(g, r)) in edge.iter_mut().zip(&p.edges) {
				*z = g as f32 - (q * 0.000002) as f32 * r as f32;
			}
			for i in 0..=n {
				for j in 0..=n {
					trans[i * (n + 1) + j] = edge[j * (n + 1) + i];
				}
			}
		}
		let coeff = q / p.budget as f64;
		let refresh = |cuts: &mut [f32], path: &[usize], a: usize, d: usize| {
			for i in a.max(1)..=d.min(n - 1) {
				cuts[i] = edge[path[i - 1] * (n + 1) + path[i]];
			}
		};
		refresh(&mut cuts, &s.order, 0, n);
		let temp = adjust * heat * amp * (0.105 * q / n as f64) * (if free || LOCAL { -2.9 * t } else { -1.45 * t }).exp();
		if total >= if LOCAL { 24000 } else { 4096 } {
			if !free && !LOCAL {
				// Measure changed links so immediate reversals do not inflate mobility.
				let mut diff = 0;
				let mut last = n;
				for &x in &s.order {
					if prev_link[x] != last {
						diff += 1;
						prev_link[x] = last;
					}
					last = x;
				}
				turnover = 0.7 * turnover + 0.3 * diff as f64 / n as f64;
				let target = if coupled { 0.64 * (1. - t).powf(1.65) + 0.021 } else { 0.26 * (1. - t).powf(0.95) + 0.023 };
				let aim = target * (350. / n as f64).powf(0.35);
				adjust = (adjust * (1. + ((aim - turnover) * 0.56).clamp(-0.060, 0.055))).clamp(0.015, 4.);
			} else {
				let target = if LOCAL { 0.009 } else { 0.012 * (1. - t).powf(1.70) + 0.00063 };
				let rate = moved as f64 / total as f64;
				if rate < target * 0.76 {
					adjust = (adjust * 1.06).min(if LOCAL { 3.2 } else { 3.0 });
				}
				if rate > target * 1.30 {
					adjust = (adjust * 0.93).max(0.015);
				}
			}
			if over > total / 4 {
				penalty = (penalty * 1.25).min(2000.);
			} else if over < total / 50 {
				penalty = (penalty * 0.95).max(1.);
			}
			total = 0;
			moved = 0;
			over = 0;
		}
		for (a, &b) in sample.iter_mut().zip(noise.iter().chain(noise.iter())) {
			*a = (temp * b) as f32;
		}
		for _ in 0..1024 {
			let offset = rng.index(8192);
			let perturb = |i: usize| sample[offset + i] as f64;
			if (if LOCAL { rng.index(8) == 0 } else { !free && rng.index(if gated { 10 } else { 57 }) == 0 })
				&& pair_step(p, &mut s, rng, &edge, temp * (if LOCAL { 0.9 } else { 0.72 }), &noise, coeff, begin, stop, penalty)
			{
				refresh(&mut cuts, &s.order, begin, stop);
				moved += 1;
				best.consider(p, &s.order, s.val);
			}

			// Reversing [a,d) preserves internal edges and sends position j to a+d-1-j.
			if symmetric && rng.index(3) == 0 {
				let a = begin + rng.index(width - 1);
				let left = if a > 0 { s.order[a - 1] } else { n };
				let first = s.order[a];
				let link = |x: usize, y: usize| edge[x * (n + 1) + y] as f64;
				let (mut lo, mut hi) = (a + 1, stop);
				let mut dc = 0;
				let mut at = a;
				let mut high = temp * noise[rng.index(8192)];
				let excess = s.val.cost - p.budget;
				for j in a..stop {
					let x = s.order[j];
					hi = hi.min(p.hi[x] + j - a + 1);
					if j >= hi || p.pred[x].iter().any(|&u| s.pos[u] >= a) {
						break;
					}
					lo = lo.max(p.lo[x] + j - a + 1);
					dc += p.out[x] * (s.sums[j].1 - s.sums[a].1) - p.price[x] * (s.sums[j].0 - s.sums[a].0);
					if j + 1 < lo || j == a {
						continue;
					}
					let y = if j + 1 < n { s.order[j + 1] } else { n };
					let tax = dc as f64 + penalty * ((excess + dc).max(0) - excess.max(0)) as f64;
					let z = link(left, x) + link(first, y) - (cuts[a] + cuts[j + 1]) as f64 - coeff * tax + perturb(j);
					if z > high {
						at = j;
						high = z;
					}
				}
				if at > a {
					s.order[a..=at].reverse();
					s.refresh(p, a, at + 1);
					s.val = p.eval(&s.order);
					refresh(&mut cuts, &s.order, a, at + 1);
					best.consider(p, &s.order, s.val);
				}
			}
			// Exchange the successors of two cuts a,c. A second exchange b,d
			// across a,c reconnects the path. See price_delta.
			if rng.index(if gated {
				2
			} else if narrow {
				5
			} else if free {
				100
			} else {
				13
			}) == 0
			{
				let span = [6, 11, 19, 33, 60][rng.index(5)].min(width - 1);
				let path = &s.order;
				let at = |i: usize| if i == n { n } else { path[i] };
				let swap = |i: usize, j: usize| {
					let left = if i == 0 { n } else { path[i - 1] };
					edge[left * (n + 1) + at(j)] + edge[path[j - 1] * (n + 1) + path[i]] - cuts[i] - cuts[j]
				};

				let mut chosen = None;
				let excess = s.val.cost - p.budget;
				// Equal shifts leave every intermediate position unchanged.
				if gated {
					let cap = [1, 1, 2, 3, 5, 9, 15][rng.index(7)];
					let len = 1 + rng.index(cap.min(width - 2));
					let i = begin + rng.index(width - len + 1);
					let x = path[i];
					let mut high = temp * noise[rng.index(8192)];
					let lo = begin.max(p.lo[x]).max(i.saturating_sub(100));
					let hi = (stop - len).min(p.hi[x]).min(i + 100);
					for j in lo..=hi {
						if i.abs_diff(j) <= len || p.lo[path[j]] > i || p.hi[path[j]] < i {
							continue;
						}
						let (a, c) = (i.min(j), i.max(j));
						let e = Edit { a, b: a + len, c, d: c + len };
						let dc = s.price_delta(e);
						let tax = dc as f64 + penalty * ((excess + dc).max(0) - excess.max(0)) as f64;
						let net = (swap(a, c) + swap(a + len, c + len)) as f64 - coeff * tax + perturb(j);
						if net > high && s.allowed(p, e) {
							chosen = Some(e);
							high = net;
						}
					}
				} else {
					let (mut win, mut a, mut c) = (f32::NEG_INFINITY, 0, 0);
					for _ in 0..8 {
						let h = 2 + rng.index(span - 1);
						let i = begin + rng.index(width - h);
						let j = i + h;
						if p.lo[path[j]] > i || p.hi[path[i]] <= i + 1 {
							continue;
						}
						let v = swap(i, j);
						if v > win {
							(win, a, c) = (v, i, j);
						}
					}
					if c != 0 {
						let mut high = temp * noise[rng.index(8192)] - win as f64;

						let mut cap = stop.min(c + [2, 4, 7, 13][rng.index(4)]);
						let mut slack = n;
						for b in a + 1..c.min(a + (cap - c) + 1) {
							slack = slack.min(p.hi[path[b - 1]] + 1 - b);
							if slack <= c - b {
								continue;
							}

							for d in c + 1..=cap.min(b + slack) {
								if p.lo[path[d - 1]] > a + (d - 1 - c) {
									cap = d - 1;
									break;
								}
								let e = Edit { a, b, c, d };
								let dc = s.price_delta(e);
								let tax = dc as f64 + penalty * ((excess + dc).max(0) - excess.max(0)) as f64;
								let value = swap(b, d) as f64 - coeff * tax + temp * noise[rng.index(8192)];
								if value > high && s.allowed(p, e) {
									chosen = Some(e);
									high = value;
								}
							}
						}
					}
				}
				total += 1;
				if excess > 0 {
					over += 1;
				}
				if let Some(e) = chosen {
					let v = s.value_after(p, e);
					s.apply(p, e, v);
					refresh(&mut cuts, &s.order, e.a, e.d);
					moved += 1;
					best.consider(p, &s.order, s.val);
				}
			}
			let max_len = match rng.index(16) {
				0..=3 => 1,
				4..=9 => 3,
				10..=12 => 7,
				13..=14 => 14,
				_ => 32,
			};
			let mut len = 1 + rng.index(max_len.min(width - 1));
			let mut a = begin + rng.index(width + 1 - len);
			let mut b = a + len;
			let target_cut = if LOCAL {
				!gated && !narrow && !free && rng.index(4) == 0
			} else {
				!free && rng.index(8) + usize::from(coupled) < if gated || narrow { 4 } else { 7 }
			};
			if target_cut {
				let key = |j: usize| {
					let left = if j == 0 { n } else { s.order[j - 1] };
					let right = if j + len == n { n } else { s.order[j + len] };
					cuts[j] + cuts[j + len] - edge[left * (n + 1) + right]
				};
				let mut v = key(a);
				let mut bits = rng.next();
				for turn in 0..if LOCAL {
					3
				} else if coupled {
					6
				} else {
					8
				} {
					if turn == 6 {
						bits = rng.next();
					}
					let j = begin + ((bits as usize & 1023) * (width + 1 - len) >> 10);
					bits >>= 10;
					let z = key(j);
					if z < v {
						a = j;
						b = j + len;
						v = z;
					}
				}
			}
			if !LOCAL && free && rng.index(5) < 4 {
				let mut i = rng.index(n);
				for _ in 0..rng.index(5) {
					let j = rng.index(n);
					if (cuts[j + 1] < cuts[i + 1] && j + 1 < n) || i + 1 == n {
						i = j;
					}
				}
				let row = &near[s.order[i]];
				if row.is_empty() {
					continue;
				}
				let nmax = 1 + rng.index(row.len());
				let mut j = s.pos[row[rng.index(nmax)]];
				for _ in 0..rng.index(5) {
					let k = s.pos[row[rng.index(nmax)]];
					if k != 0 && (j == 0 || cuts[k] < cuts[j] || i + 1 == j) {
						j = k;
					}
				}
				if i + 1 < j {
					a = i + 1;
					b = j;
					len = j - i - 1;
				} else if j < i {
					let a = j;
					let d = i + 1;
					let path = &s.order;
					let l = if a == 0 { n } else { path[a - 1] };
					let r = if d == n { n } else { path[d] };
					let w = s.sums[d].1 - s.sums[a].1;
					let o = s.sums[d].0 - s.sums[a].0;
					let link = |x: usize, y: usize| edge[x * (n + 1) + y] as f64;
					let excess = s.val.cost - p.budget;
					let mut high =
						link(l, path[a]) + link(path[i], r) - link(path[i], path[a]) - coeff * penalty * excess.max(0) as f64 + temp * noise[rng.index(8192)];
					let mut at = a;
					for cut in a + 1..d {
						let dc = o * (s.sums[cut].1 - s.sums[a].1) - w * (s.sums[cut].0 - s.sums[a].0);
						let x = path[cut - 1];
						let y = path[cut];
						let net = link(l, y) + trans[r * (n + 1) + x] as f64 - cuts[cut] as f64 - coeff * (dc as f64 + penalty * (dc + excess).max(0) as f64)
							+ perturb(cut);
						if net > high {
							high = net;
							at = cut;
						}
					}
					if at != a {
						let e = Edit { a, b: at, c: at, d };
						let v = s.value_after(p, e);
						s.apply(p, e, v);
						refresh(&mut cuts, &s.order, e.a, e.d);
						best.consider(p, &s.order, s.val);
					}
					continue;
				} else {
					continue;
				}
			}
			let route = &s.order;
			let first = route[a];
			let last = route[b - 1];
			let radius = if free { 61 } else { 115 };
			let mut l = a.saturating_sub(radius).max(begin).max(p.lo[first]).max(p.lo[last].saturating_sub(len - 1));
			let mut h = (b + radius).min(stop).min(p.hi[last] + 1).min(p.hi[first] + len);

			for i in a..if free { a } else { b } {
				let x = route[i];
				if h > b {
					h = h.min(p.hi[x] + b - i);
					for &y in &p.succ[x] {
						let pos = s.pos[y];
						if pos >= b {
							h = h.min(pos);
						}
					}
				}
				if l < a {
					l = l.max(p.lo[x].saturating_sub(i - a));
					for &y in &p.pred[x] {
						let pos = s.pos[y];
						if pos < a {
							l = l.max(pos + 1);
						}
					}
				}
				if l == a && h == b {
					break;
				}
			}
			if l == a && h == b {
				continue;
			}
			let prev = if a > 0 { route[a - 1] } else { n };
			let next = if b < n { route[b] } else { n };
			let link = |x: usize, y: usize| edge[x * (n + 1) + y] as f64;
			let o = s.sums[b].0 - s.sums[a].0;
			let w = s.sums[b].1 - s.sums[a].1;
			let old = link(prev, first) + link(last, next) - link(prev, next);
			let excess = s.val.cost - p.budget;
			let mut maxv = old + temp * noise[rng.index(8192)] - coeff * penalty * excess.max(0) as f64;
			let mut pivot = a;
			let mut feasible = false;
			let mut left = prev;
			for j in (l..a).rev() {
				if p.hi[left] < j + len {
					break;
				}
				let x = if j > 0 { route[j - 1] } else { n };
				let dc = o * (s.sums[a].1 - s.sums[j].1) - w * (s.sums[a].0 - s.sums[j].0);
				let v = trans[first * (n + 1) + x] as f64 + link(last, left) - cuts[j] as f64 - coeff * (dc as f64 + penalty * (excess + dc).max(0) as f64)
					+ perturb(j);
				if v > maxv {
					maxv = v;
					pivot = j;
				}
				left = x;
				feasible = true;
			}
			let mut right = next;
			for j in b + 1..=h {
				if p.lo[right] + len >= j {
					break;
				}
				let x = if j < n { route[j] } else { n };
				let dc = w * (s.sums[j].0 - s.sums[b].0) - o * (s.sums[j].1 - s.sums[b].1);
				let v = trans[first * (n + 1) + right] as f64 + link(last, x) - cuts[j] as f64 - coeff * (dc as f64 + penalty * (excess + dc).max(0) as f64)
					+ perturb(j);
				if v > maxv {
					maxv = v;
					pivot = j;
				}
				right = x;
				feasible = true;
			}
			if !feasible {
				continue;
			}
			total += 1;
			if excess > 0 {
				over += 1;
			}
			if pivot == a {
				continue;
			}
			let e = if pivot < a { Edit { a: pivot, b: a, c: a, d: b } } else { Edit { a, b, c: b, d: pivot } };
			let v = s.value_after(p, e);
			debug_assert!(s.allowed(p, e));
			s.apply(p, e, v);
			refresh(&mut cuts, &s.order, e.a, e.d);

			moved += 1;
			best.consider(p, &s.order, s.val);
		}
		round += 1;
		if !LOCAL && !free && round % 2 == 0 && s.val.cost <= p.budget {
			let parent = if round % 32 == 0 { &best.order } else { &archive };
			let val = splice(p, &s, parent, best.val.quality.max(1) as f64, &mut child);
			if val.cost <= p.budget && p.score(val) > best.score && p.legal(&child) {
				best.consider(p, &child, val);
			}
			if val.cost <= p.budget && p.score(val) >= p.score(s.val) {
				std::mem::swap(&mut archive, &mut child);
			} else {
				archive.copy_from_slice(&s.order);
			}
		}
	}
}

fn preferred_path(p: &Problem, best: &mut Best) {
	let n = p.n;
	if n < 2 {
		return;
	}
	for w in [0., 0.000002 * best.val.quality as f64] {
		let mut next = vec![n; n];
		let mut seen = vec![false; n];
		for x in 0..n {
			let mut top = f64::NEG_INFINITY;
			for y in 0..n {
				if x == y {
					continue;
				}
				let (g, r) = p.edge(x, y);
				let z = g as f64 - w * r as f64;
				if z > top {
					top = z;
					next[x] = y;
				}
			}
			seen[next[x]] = true;
		}
		if seen.iter().filter(|&&b| !b).count() > 1 {
			continue;
		}
		let mut order = Vec::with_capacity(n);
		for i in 0..n {
			seen.fill(false);
			let mut x = i;
			order.clear();
			while !seen[x] {
				seen[x] = true;
				order.push(x);
				x = next[x];
			}
			if order.len() == n && p.legal(&order) {
				best.consider(p, &order, p.eval(&order));
			}
		}
	}
}

#[derive(Copy, Clone, Default)]
struct Run {
	head: usize,
	tail: usize,
	o: i64,
	w: i64,
	lo: usize,
	hi: usize,
	left: usize,
	right: usize,
}
fn pair_step(p: &Problem, s: &mut Route, rng: &mut Rng, edge: &[f32], temp: f64, noise: &[f64], coeff: f64, begin: usize, stop: usize, penalty: f64) -> bool {
	let n = p.n;
	let link = |a: usize, b: usize| edge[a * (n + 1) + b] as f64;
	let width = (stop - begin).min([20, 33, 48, 72, 110, 45][rng.index(6)]);
	let l = begin + rng.index(stop - begin - width + 1);
	let r = l + width;
	// Equal lengths allow exchanging sides across a pinned position.
	let cap = [1, 2, 3, 5, 8, 12][rng.index(6)];
	let len = 1 + rng.index(cap.min(width / 2));
	let k = l + len + rng.index(width + 1 - 2 * len);
	let q = &s.order;
	let loss = |a: usize, b: usize| {
		let x = if a > 0 { q[a - 1] } else { n };
		let y = if b < n { q[b] } else { n };
		link(x, q[a]) + link(q[b - 1], y) - link(x, y)
	};
	let mut pick = |l: usize, r: usize| {
		let count = r - l - len + 1;
		let mut a = l + rng.index(count);
		let mut best = loss(a, a + len);
		for _ in 0..3 {
			let i = l + rng.index(count);
			let v = loss(i, i + len);
			if v < best {
				a = i;
				best = v;
			}
		}
		a
	};
	let a = pick(l, k);
	let b = a + len;
	let c = pick(k, r);
	let d = c + len;
	let size = 2 * len;
	let m = width - size;
	let idx = |i: usize| {
		if i < a {
			i - l
		} else if i < c {
			i - l - len
		} else {
			i - l - size
		}
	};
	let mut blocks = [Run::default(); 2];
	let mut ordered = false;
	for (z, (start, end)) in [(a, b), (c, d)].iter().copied().enumerate() {
		let h = &mut blocks[z];
		*h =
			Run { head: q[start], tail: q[end - 1], o: s.sums[end].0 - s.sums[start].0, w: s.sums[end].1 - s.sums[start].1, lo: 0, hi: n, left: 0, right: m };
		for i in start..end {
			let x = q[i];
			h.lo = h.lo.max(p.lo[x].saturating_sub(i - start));
			h.hi = h.hi.min(p.hi[x] - (i - start));
			for &y in &p.pred[x] {
				let j = s.pos[y];
				if j < l || j >= start {
					continue;
				}
				if j >= a && j < b {
					ordered = true;
				} else {
					h.left = h.left.max(idx(j) + 1);
				}
			}
			for &y in &p.succ[x] {
				let j = s.pos[y];
				if j >= r || j < end {
					continue;
				}
				if j >= c && j < d {
					ordered = true;
				} else {
					h.right = h.right.min(idx(j));
				}
			}
		}
	}
	let mut f = [0usize; 112];
	f[0] = if l == 0 { n } else { q[l - 1] };
	f[m + 1] = if r == n { n } else { q[r] };
	let mut k = 1;
	for &(i, j) in &[(l, a), (b, c), (d, r)] {
		f[k..k + j - i].copy_from_slice(&q[i..j]);
		k += j - i;
	}
	let mut last_first = m;
	let mut first_last = 0;
	for i in 0..m {
		if l + i < p.lo[f[i + 1]] {
			last_first = last_first.min(i);
		}
		if l + i + size > p.hi[f[i + 1]] {
			first_last = i + 1;
		}
	}
	let mut high = f64::NEG_INFINITY;
	let mut win = (0, 0, 0);
	for rev in 0..if ordered { 1 } else { 2 } {
		let x = blocks[rev];
		let y = blocks[1 - rev];
		let xlo = x.left.max(x.lo.saturating_sub(l));
		let xhi = x.right.min(last_first).min(x.hi.saturating_sub(l));
		let ylo = y.left.max(first_last).max(y.lo.saturating_sub(l + len));
		let yhi = y.right.min(y.hi.saturating_sub(l + len));
		if x.hi < l || y.hi < l + len || xlo > xhi || ylo > yhi || xlo > yhi {
			continue;
		}
		// Maintain the best earlier gap for X. Reset it when a fixed job
		// cannot have shift X.len. A shared gap uses the X to Y link.
		let mut top = f64::NEG_INFINITY;
		let mut from = 0;
		let pair = -coeff * (x.o * y.w) as f64;
		let (mut o, mut w) = (0i64, 0i64);
		for j in 0..=yhi {
			let prev = f[j];
			let next = f[j + 1];
			let xx = xlo <= j && j <= xhi;
			let yy = ylo <= j;
			let val_x = if xx { link(prev, x.head) - coeff * (o * x.w - w * x.o) as f64 + temp * noise[rng.index(8192)] } else { f64::NEG_INFINITY };
			if yy {
				let val_y = link(y.tail, next) - link(prev, next) + pair - coeff * (o * y.w - w * y.o) as f64 + temp * noise[rng.index(8192)];
				let apart = top + link(prev, y.head) + val_y;
				if apart > high {
					high = apart;
					win = (rev, from, j);
				}
				let joint = val_x + link(x.tail, y.head) + val_y;
				if joint > high {
					high = joint;
					win = (rev, j, j);
				}
			}
			if xx {
				let z = val_x + link(x.tail, next) - link(prev, next);
				if z > top {
					top = z;
					from = j;
				}
			}
			if j < m {
				if l + j + len < p.lo[next] || l + j + len > p.hi[next] {
					top = f64::NEG_INFINITY;
				}
				o += p.out[next];
				w += p.price[next];
			}
		}
	}
	let (rev, i, j) = win;
	if !high.is_finite() || rev == 0 && i == a - l && j == c - l - len {
		return false;
	}
	let (x, y) = if rev == 0 { (&q[a..b], &q[c..d]) } else { (&q[c..d], &q[a..b]) };
	let mut new = [0usize; 112];
	let mut k = 0;
	for &part in &[&f[1..1 + i], x, &f[1 + i..1 + j], y, &f[1 + j..1 + m]] {
		new[k..k + part.len()].copy_from_slice(part);
		k += part.len();
	}
	let mut val = s.val;
	let mut before = f[0];
	let mut after = before;
	let mut tokens = s.sums[l].0;
	for i in 0..=width {
		let (old, x) = if i < width { (q[l + i], new[i]) } else { (f[m + 1], f[m + 1]) };
		let (g, e) = p.edge(before, old);
		let (g2, e2) = p.edge(after, x);
		val.quality += (g2 - g) as i64;
		val.risk += (e2 - e) as i64;
		if i < width {
			val.cost += tokens * p.price[x] - s.sums[l + i].0 * p.price[old];
			tokens += p.out[x];
		}
		before = old;
		after = x;
	}
	if val.cost > p.budget && val.cost > s.val.cost && coeff * penalty * (val.cost - s.val.cost.max(p.budget)) as f64 > temp * 1.4 {
		return false;
	}
	s.order[l..r].copy_from_slice(&new[..width]);
	s.refresh(p, l, r);
	s.val = val;
	debug_assert_eq!(s.val, p.eval(&s.order));
	debug_assert!((0..n).all(|x| p.lo[x] <= s.pos[x] && s.pos[x] <= p.hi[x] && p.pred[x].iter().all(|&u| s.pos[u] < s.pos[x])));
	true
}

fn refine(p: &Problem, best: &mut Best, rng: &mut Rng, clock: Instant, end: f64) {
	let n = p.n;
	let start = clock.elapsed().as_secs_f64();
	if start >= end || best.val.cost > p.budget {
		return;
	}
	let free = p.free();
	let saved = best.order.clone();
	let val = best.val;
	if free {
		let mut dual = p.clone();
		std::mem::swap(&mut dual.out, &mut dual.price);
		for x in 0..n {
			for y in 0..x {
				dual.edges.swap(x * (n + 1) + y, y * (n + 1) + x);
			}
		}
		best.order.reverse();
		for j in [0, 2, 1, 3, 0, 1] {
			let now = clock.elapsed().as_secs_f64();
			if now + 0.005 >= end {
				break;
			}
			let near = live_links(&dual, best, j, rng);
			chains(&dual, best, &near, rng, clock, end.min(now + (end - start) * 0.32));
		}
		best.order.reverse();
	}
	mix::<true>(p, best, &[], rng, clock, end, 0.45);
	let actual = p.eval(&best.order);
	if actual != best.val || !p.legal(&best.order) || p.score(actual) <= p.score(val) {
		best.order = saved;
		best.val = val;
		best.score = p.score(val);
	}
}

fn solve(p: &Problem, clock: Instant) -> Vec<usize> {
	let n = p.n;
	let mut best = Best { order: vec![], val: Value::default(), score: f64::NEG_INFINITY };
	if n <= 10 {
		enumerate(p, &mut Vec::with_capacity(n), 0, 0, p.base, &mut best);
		return best.order;
	}
	let limit = SEARCH_SECONDS;
	let mut rng = Rng(0x1234_7abd_e321_65f9);
	for round in 0..36 {
		if round == 28 && best.val.cost <= p.budget {
			break;
		}
		let mut q = construct(p, round, &mut rng);
		if round == 0 && n <= 21 {
			min_cost_window(p, &mut q, 0, clock, limit.min(0.5));
		}
		best.consider(p, &q, p.eval(&q));
		if clock.elapsed().as_secs_f64() > 0.5 {
			break;
		}
	}
	if (0..n).all(|x| p.lo[x] == p.hi[x]) {
		return best.order;
	}
	if best.val.cost > p.budget {
		if let Some(q) = budget_beam(p, clock) {
			best.consider(p, &q, p.eval(&q));
		}
	}

	if best.val.cost > p.budget {
		for r in [5, 7, 10, 16, 24, 30] {
			if frontier(p, &mut best, r, 1., clock, 1.15).is_none() || best.val.cost <= p.budget {
				break;
			}
		}
	}
	if locked(p, &best) || (best.val.cost <= p.budget && p.base.quality == 0 && p.edges.iter().all(|e| e.0 == 0)) {
		return best.order;
	}
	let near = neighbors(p);
	assignment_seed(p, &mut best, clock, limit * 0.19);
	let mut pass = 0;
	while best.val.cost > p.budget && clock.elapsed().as_secs_f64() < REPAIR_SECONDS {
		let now = clock.elapsed().as_secs_f64();
		let heat = if pass == 0 { 1.0 } else { 0.3 + rng.unit() * 0.42 };
		anneal(p, &mut best, &near, &mut rng, clock, REPAIR_SECONDS.min(now + 0.15), heat);
		if best.val.cost > p.budget {
			let mut q = best.order.clone();
			let m = 15.min(n);
			let mut a = rng.index(m);
			while a + m <= n && clock.elapsed().as_secs_f64() < REPAIR_SECONDS - 0.03 {
				min_cost_window(p, &mut q[a..a + m], a, clock, REPAIR_SECONDS - 0.015);
				a += m;
			}
			best.consider(p, &q, p.eval(&q));
		}
		pass += 1;
	}
	let start = clock.elapsed().as_secs_f64();
	if best.val.cost > p.budget {
		preferred_path(p, &mut best);
	}
	if best.val.cost > p.budget || start >= limit {
		return best.order;
	}
	let fallback = best.order.clone();
	let until = |f: f64| start + f * (limit - start);
	let free = p.free();
	let span = (0..n).map(|x| p.hi[x] - p.lo[x]).max().unwrap();
	if span <= 30 {
		let mut tax = 1.0;
		let mut low = 1.0;
		let mut high = 0.;
		for _ in 0..10 {
			let old = best.val;
			let Some(v) = frontier(p, &mut best, span, tax, clock, until(0.19)) else {
				break;
			};
			if v == old && tax == 1.0 && v.quality > 0 {
				return best.order;
			}
			if v.cost > p.budget {
				low = tax;
			} else if tax > 1. {
				high = tax;
			}
			tax = if high > 0. {
				(low + high) * 0.5
			} else if v.cost > p.budget {
				tax * 2.
			} else {
				1.
			};
		}
	}
	if free {
		let strict = 100 * best.val.cost as i128 > 97 * p.budget as i128 && p.out.iter().enumerate().any(|(i, &o)| o * p.price[0] != p.out[0] * p.price[i]);
		let search = |cost: i64| if strict && 500 * cost as i128 > 499 * p.budget as i128 { anneal } else { mix::<false> };
		search(best.val.cost)(p, &mut best, &near, &mut rng, clock, until(0.83), 1.);
		chains(p, &mut best, &near, &mut rng, clock, until(0.84));
		let a = live_links(p, &best, 0, &mut rng);
		search(best.val.cost)(p, &mut best, &a, &mut rng, clock, until(0.94), 0.4);
		for j in 0..11 {
			let stop = until(0.94 + 0.052 * (j + 1) as f64 / 11.);
			if clock.elapsed().as_secs_f64() >= stop {
				continue;
			}
			let a = live_links(p, &best, j, &mut rng);
			chains(p, &mut best, &a, &mut rng, clock, stop);
		}
	} else {
		mix::<false>(p, &mut best, &near, &mut rng, clock, until(0.972), 1.);
		let mut j = 0;
		while clock.elapsed().as_secs_f64() < until(0.992) {
			let stop = (clock.elapsed().as_secs_f64() + 0.027).min(until(0.992));
			let links = live_links(p, &best, j, &mut rng);
			chains(p, &mut best, &links, &mut rng, clock, stop);
			j += 1;
		}
	}
	for r in [5, 6, 7, 8] {
		if frontier(p, &mut best, r, 1., clock, limit).is_none() {
			break;
		}
	}
	preferred_path(p, &mut best);
	refine(p, &mut best, &mut rng, clock, POLISH_SECONDS);
	if p.legal(&best.order) && p.score(p.eval(&best.order)) >= p.score(p.eval(&fallback)) {
		best.order
	} else {
		fallback
	}
}

fn main() {
	let clock = Instant::now();
	let p = Problem::read();
	let order = solve(&p, clock);
	if p.legal(&order) {
		let ids: Vec<_> = order.iter().map(|&x| (x + 1).to_string()).collect();
		println!("{}", ids.join(" "));
	}
}
