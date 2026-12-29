declare global {
  var ahead: Record<string, Promise<Response>> | undefined;
}

export function fetchFile(url: string): Promise<Response> {
  const answer = globalThis.ahead?.[url];
  delete globalThis.ahead?.[url];
  return answer ?? fetch(url);
}
