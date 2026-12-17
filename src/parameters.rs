#![allow(non_snake_case)]

//! SPSA-tunable search parameters.
//!
//! Every parameter is exposed as a regular UCI spin option with its default
//! value equal to the tuned constant used before this mechanism existed.
//! Reading a parameter is a relaxed atomic load, so defaults preserve the
//! exact engine behaviour while OpenBench can drive SPSA tuning purely by
//! sending `setoption` commands.

macro_rules! define {
    {$($name:ident: $value:expr, $min:expr, $max:expr; )*} => {
        pub fn set_parameter(name: &str, value: &str) -> bool {
            $(
                if name.eq_ignore_ascii_case(stringify!($name)) {
                    let Ok(parsed) = value.parse::<i32>() else {
                        return false;
                    };
                    parameters::$name.store(
                        parsed.clamp($min, $max),
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    return true;
                }
            )*
            let _ = value;
            false
        }

        pub fn print_options() {
            $(
                println!(
                    "option name {} type spin default {} min {} max {}",
                    stringify!($name), $value, $min, $max
                );
            )*
        }

        $(
            #[inline(always)]
            pub fn $name() -> i32 {
                parameters::$name.load(std::sync::atomic::Ordering::Relaxed)
            }
        )*

        #[allow(non_upper_case_globals)]
        mod parameters {
            $(
                pub static $name: std::sync::atomic::AtomicI32 =
                    std::sync::atomic::AtomicI32::new($value);
            )*
        }
    };
}

define! {
    ASPIRATION_DELTA: 23, 8, 64;
    RFP_SCALE: 1140, 512, 2048;
    NMP_BASE: 4407, 2500, 6400;
    LMR_BASE: 269, 96, 512;
    LMR_QUIET: 2432, 1024, 4096;
    LMR_NOISY: 1687, 768, 3072;
    LMP_BASE: 2818, 1000, 6000;
    FUTILITY_MARGIN: 79, 20, 160;
    QUIET_HISTORY_BONUS: 184, 80, 320;
    QSEARCH_SEE_MARGIN: 74, 20, 160;
}
