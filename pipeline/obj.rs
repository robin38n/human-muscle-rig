mod handed;

use handed::{Filled, Given};

fn three<T>(words: &str, read: fn(&str) -> Option<T>) -> Option<[T; 3]> {
    let mut read = words.split_ascii_whitespace().map(read);
    let three = [read.next()??, read.next()??, read.next()??];
    read.next().is_none().then_some(three)
}

fn corner(word: &str) -> Option<usize> {
    let (point, normal) = word.split_once('/')?;
    normal.strip_prefix('/')?.parse::<usize>().ok()?.checked_sub(1)?;
    point.parse::<usize>().ok()?.checked_sub(1)
}

fn put<T>(free: Option<&mut T>, found: Option<T>) -> bool {
    free.zip(found).map(|(free, found)| *free = found).is_some()
}

#[unsafe(no_mangle)]
pub extern "C" fn obj(data: Given<u8>, mut points: Filled<[f64; 3]>, mut faces: Filled<[usize; 3]>) -> bool {
    let (mut points, mut faces) = (points.iter_mut(), faces.iter_mut());
    str::from_utf8(&data).is_ok_and(|text| {
        text.lines().all(|row| match row.split_once(' ') {
            Some(("v", words)) => put(points.next(), three(words, |word| word.parse().ok())),
            Some(("f", words)) => put(faces.next(), three(words, corner)),
            _ => true,
        })
    })
}
