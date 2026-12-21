// A phone, a small screen worked by touch, gets a layout of its own (docs/adr/viewer-phone.md): the class `phone` on the
// page turns styles/phone.css on, which hides what a phone has no room or no use for; a component asks `phone.on` where
// something else takes a part's place.

const PHONE = "(pointer: coarse) and (max-width: 719px), (pointer: coarse) and (max-height: 499px)";

/**
 * `on`: the page is on a phone; `open`: the sheet of the chosen tab stands over the bar of tabs, as high as the figure
 * above it or, `tall`, over the whole screen.
 */
export const phone = $state({ on: false, open: false, tall: false });

/** Follow the window from now on: a tablet's narrow split view is a phone too. */
export function watchPhone() {
  const query = matchMedia(PHONE);
  const set = () => {
    phone.on = query.matches;
    document.documentElement.classList.toggle("phone", phone.on);
  };
  set();
  query.addEventListener("change", set);
}

const SWIPE = 24; // px a finger moves to say up or down

/** The sheet after a press on its grabber, or a swipe by `dy` pixels (down is positive): a size up or down. */
export function sized(sheet: { open: boolean; tall: boolean }, dy = SWIPE): { open: boolean; tall: boolean } {
  if (dy <= -SWIPE) return { open: true, tall: true };
  if (dy < SWIPE) return sheet;
  return { open: sheet.tall, tall: false };
}
