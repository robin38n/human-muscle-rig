const LANES: usize = 16;

pub fn run(of: bool, cells: &[bool]) -> usize {
    let alike = |cells: &&[bool; LANES]| cells.iter().fold(true, |all, cell| all & (*cell == of));
    let whole = LANES * cells.as_chunks::<LANES>().0.iter().take_while(alike).count();
    whole + cells[whole..].iter().take_while(|cell| **cell == of).count()
}
