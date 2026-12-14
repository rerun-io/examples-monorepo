//! The iOS replay on a host, for reference numbers: `replay_dir '<request json>'`.
fn main() {
    let request = std::env::args().nth(1).unwrap_or_default();
    println!("{}", slam_rs_ios::run_json(&request));
}
