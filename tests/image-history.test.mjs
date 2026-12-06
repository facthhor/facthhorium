import assert from "node:assert/strict";
import test from "node:test";
import extension, { dropCount, byteBudget } from "../pi/facthhorium-images.ts";

let send;
extension({ on(name, handler) { assert.equal(name, "context"); send = handler; } });
const ctx = { model: { provider: "llamaswap", id: "inkling-2-facthhorium" } };
const image = {type:"image",data:"pixel",mimeType:"image/png"};
const observe = (n) => ({role:"toolResult",toolName:"look",toolCallId:String(n),content:[{type:"text",text:String(n)},image]});
const reply = {role:"assistant",content:[{type:"text",text:"next"}]};
const images = (messages) => messages.flatMap(m=>m.content).filter(b=>b.type==="image").length;

test("preserves user attachments, other tools and the current observation while aging old look results", () => {
  const user = {role:"user",content:[image]};
  const other = {...observe(-1),toolName:"read"};
  const turns = Array.from({length:20},(_,n)=>[reply,observe(n)]).flat();
  const messages=[user,other,...turns];
  const out=send({messages},ctx).messages;
  // 22 images: one batch of 8 dropped, 14 kept.
  assert.equal(images(out),14);
  assert.equal(out[0],user);
  assert.equal(out[1],other);
  assert.equal(out.at(-1),messages.at(-1));
  assert.equal(out[3].toolCallId,"0");
  assert.equal(out[3].content[0].text,"0");
  assert.match(out[3].content[1].text,/Earlier look screenshot omitted/);
  assert.equal(messages[3].content[1],image);
});

test("drops small screenshots in runs of 8 so the kept count stays between 9 and 16", () => {
  // One current screenshot plus total - 1 older ones, each far under 1.5 MiB.
  const drop = (total) => dropCount(Array(total - 1).fill(5), [5]);
  for (let total = 1; total <= 16; total++) assert.equal(drop(total), 0);
  for (let total = 17; total <= 200; total++) {
    const kept = total - drop(total);
    assert.ok(kept >= 9 && kept <= 16, `total ${total} kept ${kept}`);
    assert.equal(drop(total) % 8, 0);
  }
});

test("keeps the request prefix byte-identical between trims", () => {
  // One screenshot per turn. Between batch boundaries, each request must
  // start with exactly the previous request, so Loom's prefix cache hits.
  let previous, changes = 0;
  for (let n = 1; n <= 40; n++) {
    const messages = [{role:"user",content:[{type:"text",text:"go"}]},
      ...Array.from({length:n},(_,i)=>[reply,observe(i)]).flat()];
    const out = (send({messages},ctx) ?? {messages}).messages;
    assert.ok(images(out) <= 16);
    if (previous) {
      const before = JSON.stringify(previous);
      const now = JSON.stringify(out.slice(0, previous.length));
      if (before !== now) changes++;
    }
    previous = out;
  }
  // Trims first apply at 17 images, then at 25 and 33.
  assert.equal(changes, 3);
});

test("leaves other profiles, fitting requests, and oversized explicit inputs intact", () => {
  assert.equal(send({messages:[observe(0)]},ctx),undefined);
  const messages=[{role:"user",content:Array(17).fill(image)},observe(0)];
  assert.equal(send({messages},ctx),undefined);
  assert.equal(send({messages},{model:{provider:"llamaswap",id:"other"}}),undefined);
});

test("ages browser_capture and browser_action images like look results", () => {
  const browse = (n, toolName) => ({role:"toolResult",toolName,toolCallId:String(n),content:[{type:"text",text:String(n)},image]});
  const turns = Array.from({length:20},(_,n)=>[reply,browse(n, n % 2 ? "browser_action" : "browser_capture")]).flat();
  const out=send({messages:turns},ctx).messages;
  assert.equal(images(out),12);
  assert.match(out[1].content[1].text,/Earlier browser_capture screenshot omitted/);
  assert.match(out[3].content[1].text,/Earlier browser_action screenshot omitted/);
});

test("keeps the request's image bytes under the budget, in stable runs", () => {
  // test_5's storm screenshot: 1,528,713 PNG bytes, 2,038,284 in base64.
  const big = {type:"image",data:"A".repeat(2038284),mimeType:"image/png"};
  const capture = (n) => ({role:"toolResult",toolName:"browser_capture",toolCallId:String(n),content:[{type:"text",text:String(n)},big]});
  let previous = 0, changes = 0;
  for (let n = 1; n <= 40; n++) {
    const messages = Array.from({length:n},(_,i)=>[reply,capture(i)]).flat();
    const out = send({messages},ctx)?.messages ?? messages;
    const kept = out.flatMap(m=>m.content).filter(b=>b.type==="image");
    assert.ok(kept.reduce((a,b)=>a+b.data.length,0) <= byteBudget, `fits at ${n}`);
    assert.equal(out.at(-1), messages.at(-1));
    const dropped = n - kept.length;
    assert.ok(dropped >= previous);
    if (dropped !== previous) changes++;
    previous = dropped;
  }
  // Trims at 13, 20, 26, 32 and 38 captures: one per 12 MiB run.
  assert.equal(changes, 5);
  assert.equal(dropCount([1e6, 1e6], []), 0);
  // The current results alone over the budget: drop everything droppable, send the rest as is.
  assert.equal(dropCount([1e6, 1e6], [30e6]), 2);
});

test("trims for the DFlash2 presets' ids too", () => {
  const turns = Array.from({length:20},(_,n)=>[reply,observe(n)]).flat();
  for (const id of ["inkling-2-dflash2-xs", "inkling-2-dflash2-km"]) {
    const out = send({messages:turns},{model:{provider:"llamaswap",id}});
    assert.ok(out, id);
    assert.ok(images(out.messages) <= 16, id);
  }
});

