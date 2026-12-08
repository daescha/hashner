//! C ABI over [`Model`]; include/hashner.h documents each function and its safety contract.
#![allow(clippy::missing_safety_doc)]
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use rustc_hash::FxHashMap;

use crate::Model;

// Labels as C strings, so entities carry an index and C reads the name without a copy.
pub struct HashnerModel {
    model: Model,
    labels: Vec<CString>,
    index: FxHashMap<String, u32>,
}

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const _: fn() = || {
    fn sync<T: Send + Sync>() {}
    sync::<HashnerModel>();
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashnerEntity {
    pub start: usize,
    pub end: usize,
    pub label: u32,
}

fn set_err(err: *mut *mut c_char, msg: String) {
    if !err.is_null() {
        let msg = CString::new(msg.replace('\0', " ")).unwrap_or_default();
        unsafe { *err = msg.into_raw() };
    }
}

fn guard<T>(err: *mut *mut c_char, fail: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            set_err(err, e);
            fail
        }
        Err(_) => {
            set_err(err, "hashner: panic".into());
            fail
        }
    }
}

#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub unsafe extern "C" fn hashner_model_load(dir: *const c_char, err: *mut *mut c_char) -> *mut HashnerModel {
    guard(err, ptr::null_mut(), || {
        if dir.is_null() {
            return Err("hashner: null model dir".into());
        }
        let dir = unsafe { CStr::from_ptr(dir) }
            .to_str()
            .map_err(|e| format!("hashner: model dir: {e}"))?;
        let model = Model::load(dir).map_err(|e| e.to_string())?;
        let names: Vec<String> = model.labels().into_iter().map(String::from).collect();
        let index = names.iter().enumerate().map(|(i, l)| (l.clone(), i as u32)).collect();
        let labels = names.into_iter().map(|l| CString::new(l).unwrap_or_default()).collect();
        Ok(Box::into_raw(Box::new(HashnerModel { model, labels, index })))
    })
}

#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub unsafe extern "C" fn hashner_model_free(m: *mut HashnerModel) {
    if !m.is_null() {
        drop(unsafe { Box::from_raw(m) });
    }
}

#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub unsafe extern "C" fn hashner_label_count(m: *const HashnerModel) -> u32 {
    unsafe { &*m }.labels.len() as u32
}

#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub unsafe extern "C" fn hashner_label(m: *const HashnerModel, i: u32) -> *const c_char {
    unsafe { &*m }.labels.get(i as usize).map_or(ptr::null(), |l| l.as_ptr())
}

#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub unsafe extern "C" fn hashner_entities(
    m: *const HashnerModel,
    text: *const u8,
    len: usize,
    out: *mut *mut HashnerEntity,
    n: *mut usize,
    err: *mut *mut c_char,
) -> i32 {
    unsafe {
        *out = ptr::null_mut();
        *n = 0;
    }
    guard(err, -1, || {
        if m.is_null() {
            return Err("hashner: null model".into());
        }
        let m = unsafe { &*m };
        let bytes = if len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(text, len) }
        };
        let text = std::str::from_utf8(bytes).map_err(|e| format!("hashner: text: {e}"))?;
        let ents: Box<[HashnerEntity]> = m
            .model
            .entities(text)
            .into_iter()
            .map(|e| HashnerEntity {
                start: e.start,
                end: e.end,
                label: m.index[&e.label],
            })
            .collect();
        if !ents.is_empty() {
            unsafe {
                *n = ents.len();
                *out = Box::into_raw(ents) as *mut HashnerEntity;
            }
        }
        Ok(0)
    })
}

#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub unsafe extern "C" fn hashner_entities_free(e: *mut HashnerEntity, n: usize) {
    if !e.is_null() {
        drop(unsafe { Box::from_raw(ptr::slice_from_raw_parts_mut(e, n)) });
    }
}

#[cfg_attr(feature = "c-abi", unsafe(no_mangle))]
pub unsafe extern "C" fn hashner_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(dir: &str) -> (*mut HashnerModel, Option<String>) {
        let dir = CString::new(dir).unwrap();
        let mut err = ptr::null_mut();
        let m = unsafe { hashner_model_load(dir.as_ptr(), &mut err) };
        let msg = (!err.is_null()).then(|| {
            let s = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
            unsafe { hashner_string_free(err) };
            s
        });
        (m, msg)
    }

    fn run(m: *const HashnerModel, text: &[u8]) -> Result<Vec<(usize, usize, String)>, String> {
        let (mut out, mut n, mut err) = (ptr::null_mut(), 0, ptr::null_mut());
        if unsafe { hashner_entities(m, text.as_ptr(), text.len(), &mut out, &mut n, &mut err) } != 0 {
            let s = unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned();
            unsafe { hashner_string_free(err) };
            return Err(s);
        }
        let got = (0..n)
            .map(|i| {
                let e = unsafe { *out.add(i) };
                let l = unsafe { CStr::from_ptr(hashner_label(m, e.label)) };
                (e.start, e.end, l.to_str().unwrap().to_string())
            })
            .collect();
        unsafe { hashner_entities_free(out, n) };
        Ok(got)
    }

    #[test]
    fn load_error_names_the_file() {
        let (m, err) = load("/nonexistent/hashner-model");
        assert!(m.is_null());
        assert!(err.unwrap().contains("/nonexistent/hashner-model"));
        let (mut e, nul) = (ptr::null_mut(), ptr::null());
        assert!(unsafe { hashner_model_load(nul, &mut e) }.is_null());
        unsafe { hashner_string_free(e) };
        assert!(unsafe { hashner_model_load(nul, ptr::null_mut()) }.is_null());
        unsafe { hashner_model_free(ptr::null_mut()) };
        unsafe { hashner_entities_free(ptr::null_mut(), 0) };
    }

    #[test]
    fn null_model_is_an_error() {
        assert_eq!(run(ptr::null(), b"x").unwrap_err(), "hashner: null model");
    }

    #[test]
    fn entities_match_the_rust_api() {
        let Ok(dir) = std::env::var("NER_RS_MODEL") else { return };
        let (m, err) = load(&dir);
        assert!(err.is_none(), "{err:?}");
        let model = &unsafe { &*m }.model;
        let n = unsafe { hashner_label_count(m) };
        assert_eq!(n as usize, model.labels().len());
        assert!(unsafe { hashner_label(m, n) }.is_null());
        assert!(run(m, b"").unwrap().is_empty());
        assert!(run(m, b"\xff").unwrap_err().starts_with("hashner: text:"));
        let text = "Ünal Öztürk 😀 flew from Chicago to Berlin with Maria Lopez of Siemens.";
        let want: Vec<_> = model.entities(text).into_iter().map(|e| (e.start, e.end, e.label)).collect();
        assert!(!want.is_empty());
        let mp = m as usize;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..5 {
                        assert_eq!(run(mp as *const HashnerModel, text.as_bytes()).unwrap(), want);
                    }
                });
            }
        });
        unsafe { hashner_model_free(m) };
    }
}
