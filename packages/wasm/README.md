# `@zemberek/wasm`

Zero-dependency TypeScript / ESM client for the [`zemberek-rs`](https://github.com/mdakin/zemberek-rs) WebAssembly Turkish NLP engine (`zemberek_wasm.wasm` + `.zmbk` zero-copy model packs).

Works across Browser Web Workers, Node.js `18+`, Bun, Deno, and Edge runtimes.

## Usage

```ts
import { ZemberekWasmClient } from "@zemberek/wasm";

const client = await ZemberekWasmClient.instantiate(await fetch("/zemberek_wasm.wasm"));
await client.loadPackFromResponse(await fetch("/zemberek_studio.zmbk"));

const issues = client.checkParagraph("Yarin sabah kutuphaneye gidicem, olurmu?");
const fixed = client.normalize("Yarin sabah kutuphaneye gidicem, olurmu?");
const restored = client.deasciify("Bugun toplanti saat ucte baslayacak.");
const tokens = client.analyzeDisambiguate("Elmanın suyunu sık.");
```

## License

Apache-2.0
