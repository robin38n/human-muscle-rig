<script lang="ts">
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import Seg from "./Seg.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const LANGS: Lang[] = ["en", "de"];
</script>

<Seg
  label={t(viewer.lang, "language")}
  options={LANGS.map((code) => ({ id: code, text: code.toUpperCase(), lang: code }))}
  value={viewer.lang}
  onchoose={(code) => viewer.setLang(code)}
/>
