// The files that index.html asks for with the page, before the script is there to load them, by URL. Not by rel="preload":
// Safari loads a file anew that is still on its way by that.
declare global {
  var ahead: Record<string, Promise<Response>> | undefined;
}

/** A file: the answer that is on its way, for the first who asks, else `fetch`. */
export function fetchFile(url: string): Promise<Response> {
  const answer = globalThis.ahead?.[url];
  delete globalThis.ahead?.[url]; // it can be read once
  return answer ?? fetch(url);
}
