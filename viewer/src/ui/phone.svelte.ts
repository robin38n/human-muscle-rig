const PHONE = "(pointer: coarse) and (max-width: 719px), (pointer: coarse) and (max-height: 499px)";

export const phone = $state({ on: false, open: false, tall: false });

export function watchPhone() {
  const query = matchMedia(PHONE);
  const set = () => {
    phone.on = query.matches;
    document.documentElement.classList.toggle("phone", phone.on);
  };
  set();
  query.addEventListener("change", set);
}

const SWIPE = 24;

export function sized(sheet: { open: boolean; tall: boolean }, dy = SWIPE): { open: boolean; tall: boolean } {
  if (dy <= -SWIPE) return { open: true, tall: true };
  if (dy < SWIPE) return sheet;
  return { open: sheet.tall, tall: false };
}
