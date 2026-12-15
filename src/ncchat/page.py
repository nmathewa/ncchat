"""The chat panel of the viewer's page (gmpas's or ncvista's), and the routes behind it.

The viewer's own page has three slots for an add-on -- its styles, a panel at the
top of the right column, its script -- and calls the functions an add-on
puts in ADDON_BOOT once the page has loaded (_dressed in its viewer). This
module fills them, and answers what the panel asks of the server:

  meta()                  what the page shows of chat.conf (no key)
  get(path, q, viewer)    GET /api/chat: a request in words, as a script
  post(path, given)       POST /api/chat/config: the model form, saved

Each answer is (status, body as a dict). The viewer keeps its own checks --
the host a request names, the Origin of a POST -- in front of all of them.
"""

from __future__ import annotations

from . import ChatError, ask, save_settings, settings

CSS = """#chatcfg summary{cursor:pointer;color:var(--dim);font-size:11px;margin-top:8px}
#chatcfg input,#chatcfg select{width:100%;box-sizing:border-box}
#chatcfg label{display:block;margin-top:6px}
#chathint.bad,#cfghint.bad{color:#e88}
/* With a model to ask, the right panel is the chat box and what cannot be
   asked for: animation, export, the probe. The rest is one button away. */
body.chat #right{width:300px}
body.chat:not(.allctl) #projsec,body.chat:not(.allctl) #cmapsec,
body.chat:not(.allctl) #coloursec,body.chat:not(.allctl) #rangesec,
body.chat:not(.allctl) #extentsec{display:none!important}
#chatText{width:100%;box-sizing:border-box;resize:vertical;font:12px inherit}
#chatlog{max-height:260px;overflow-y:auto;margin-bottom:6px}
#chatlog .q{color:var(--fg);margin:6px 0 2px}
#chatlog .a{font:11px monospace;white-space:pre-wrap;color:var(--dim);
            border-left:2px solid var(--line);padding-left:6px}
#chatlog .a.bad{color:#e88}
#chatlog .a.said{font:inherit;color:var(--fg)}
#chatMode{display:none;align-items:center;gap:10px;margin-top:8px}
#chatKnob{width:28px;height:28px;border-radius:50%;border:1px solid var(--line);padding:0;
  position:relative;flex:none;background:none;cursor:pointer}
#chatKnob::after{content:"";position:absolute;left:12.5px;top:3px;width:2px;height:9px;
  border-radius:1px;background:var(--fg);transform-origin:1px 10px;
  transform:rotate(var(--turn,0deg));transition:transform .15s}
#chatStops{display:flex;gap:2px}
#chatStops button{background:none;border:0;padding:2px 5px;cursor:pointer;font-size:11px;
  color:var(--dim)}
#chatStops button[aria-checked=true]{color:var(--fg);font-weight:600}
#chatlog .pick{display:block;width:100%;text-align:left;margin:3px 0}
#chatlog .ran{font:11px monospace;white-space:pre-wrap;color:var(--dim);opacity:.8;
  border-left:2px solid var(--dim);padding-left:6px;margin:2px 0 6px}
"""

PANEL = """  <div class="sec" id="chatsec" style="display:none"><label>ask</label>
    <div id="chatlog"></div>
    <textarea id="chatText" maxlength="500" rows="2" spellcheck="false"
      placeholder="wind speed over Africa, in Mercator"></textarea>
    <div class="row" style="margin-top:6px"><button id="chatGo" style="flex:1">ask</button>
      <button id="chatAll" title="show or hide the other controls">controls</button></div>
    <div id="chatMode">
      <button id="chatKnob" type="button" aria-label="turn the model dial"></button>
      <div id="chatStops" role="radiogroup" aria-label="which model answers"></div>
    </div>
    <div class="hint" id="chathint"></div>
    <details id="chatcfg"><summary>model</summary>
      <!-- a form, because browsers warn about a password field outside one -->
      <form id="cfgForm" style="margin:0">
      <label for="cfgProvider">provider</label>
      <select id="cfgProvider"></select>
      <label for="cfgUrl">url</label>
      <input id="cfgUrl" spellcheck="false" autocomplete="off"
        placeholder="http://127.0.0.1:11434">
      <label for="cfgModel">model</label>
      <input id="cfgModel" spellcheck="false" autocomplete="off" placeholder="qwen3:8b">
      <label for="cfgKey">API key</label>
      <input id="cfgKey" type="password" autocomplete="off" placeholder="none">
      <div class="row" style="margin-top:6px"><button id="cfgSave" type="submit" style="flex:1">save</button>
        <button id="cfgClear" type="button" title="remove the saved key">forget key</button></div>
      </form>
      <div class="hint" id="cfghint"></div>
    </details>
  </div>
"""

JS = """// Asking in words: a model the user runs writes the script, the server checks
// it as it checks any script, and it lands in the script box -- so what was
// understood is on the page to read and to correct.
function chatSay(text, bad){
  const h=$("#chathint"); h.textContent=text; h.classList.toggle("bad", !!bad);
}
const CHAT=[];
function chatLine(cls, text){
  const d=document.createElement("div"); d.className=cls; d.textContent=text;
  $("#chatlog").append(d); $("#chatlog").scrollTop=1e9;
  return d;
}
// The right panel is the chat box. With a model named in chat.conf it asks
// that model; with none, its model form is open and asking waits for it.
const PLACEHOLDER={ollama:"http://127.0.0.1:11434", openai:"http://127.0.0.1:8000/v1",
                   anthropic:"https://api.anthropic.com"};
// The dial: which model answers what ncchat cannot read itself. Its stops are
// those the named models allow, from "nothing leaves" to "sent to the cloud".
const MODE_SAID={local:"stays on this machine", auto:"both models, as chat.conf says",
                cloud:"each request is sent to the cloud"};
let MODE="";
// the line under the dial never names a model the dial has ruled out
function chatWho(){
  const c=M.chat;
  chatSay(MODE==="local" || MODE==="cloud" ? MODE_SAID[MODE] :
    `answered by ${c.model}`+(c.advisor ? `, advised by ${c.advisor}` : ""));
}
function chatTurn(list, name){
  MODE=name;
  const at=list.indexOf(name), span=list.length>2 ? 55 : 45;
  $("#chatKnob").style.setProperty("--turn",
    (list.length>1 ? -span+at*(2*span/(list.length-1)) : 0)+"deg");
  $("#chatKnob").title=MODE_SAID[name];
  $("#chatStops").querySelectorAll("button").forEach(b=>
    b.setAttribute("aria-checked", b.dataset.mode===name));
}
function chatModes(c){
  const list=["local","auto","cloud"].filter(n=>(c.modes||[]).includes(n));
  $("#chatMode").style.display=list.length>1 ? "flex" : "none";
  $("#chatStops").textContent="";
  const pick=name=>{ chatTurn(list, name); chatWho();
    try{ localStorage.setItem("ncchat.mode", name); }catch(e){} };
  list.forEach(n=>{ const b=document.createElement("button");
    b.type="button"; b.role="radio"; b.dataset.mode=n; b.textContent=n;
    b.title=MODE_SAID[n]; b.onclick=()=>pick(n); $("#chatStops").append(b); });
  $("#chatKnob").onclick=()=>pick(list[(list.indexOf(MODE)+1)%list.length]);
  let kept=""; try{ kept=localStorage.getItem("ncchat.mode")||""; }catch(e){}
  chatTurn(list, list.includes(kept) ? kept : "auto");
}
// the buttons of a question ncchat asks itself: each carries its script
function chatPick(line, choices, before){
  choices.forEach(c=>{
    const b=document.createElement("button"); b.className="pick"; b.textContent=c.label;
    b.onclick=async ()=>{
      line.querySelectorAll("button").forEach(x=>x.disabled=true);
      $("#scriptBox").value=c.script;
      CHAT.push({request:c.label, reply:c.script, view:before});
      chatLine("a", c.script.trim());
      await scriptRun(c.script);
    };
    line.append(b);
  });
  $("#chatlog").scrollTop=1e9;
}
function chatBoot(){
  if(!M.chat || !M.script) return;
  $("#chatsec").style.display="";
  const c=M.chat;
  if(!$("#cfgProvider").options.length)
    (c.providers||["ollama"]).forEach(n=>{ const o=document.createElement("option");
      o.value=o.textContent=n; $("#cfgProvider").append(o); });
  $("#cfgProvider").value=c.provider||"ollama";
  $("#cfgUrl").value=c.url||""; $("#cfgModel").value=c.model||"";
  $("#cfgUrl").placeholder=PLACEHOLDER[$("#cfgProvider").value]||"";
  $("#cfgKey").value="";
  $("#cfgKey").placeholder=c.has_key ? "saved \u2014 leave empty to keep" : "none";
  $("#cfgClear").style.display=c.has_key ? "" : "none";
  $("#chathint").style.whiteSpace="pre-wrap";
  if(c.error || !c.configured){
    // with no model, ncchat still reads plain requests itself (ncchat.parse)
    $("#chatGo").disabled=false; $("#chatAll").style.display="none";
    $("#chatcfg").open=true;
    chatSay(c.error || "ncchat reads plain requests itself; name a model below for the rest",
            !!c.error);
    return;
  }
  $("#chatGo").disabled=false; $("#chatAll").style.display="";
  document.body.classList.add("chat");
  $("#right h1").textContent="ask";
  chatModes(c);
  chatWho();
  relayout();
}
async function chatSave(clear){
  const body={provider:$("#cfgProvider").value, url:$("#cfgUrl").value.trim(),
              model:$("#cfgModel").value.trim()};
  const key=$("#cfgKey").value.trim();
  if(key) body.key=key;
  if(clear) body.clear_key=true;
  $("#cfgSave").disabled=true;
  try{
    const r=await fetch("api/chat/config", {method:"POST",
      headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
    const d=await r.json().catch(()=>({error:`the server answered ${r.status}`}));
    if(!r.ok){ $("#cfghint").textContent=d.error; $("#cfghint").classList.add("bad"); return; }
    M.chat=d; $("#cfghint").classList.remove("bad");
    $("#cfghint").textContent=clear ? "the key is forgotten" : "saved";
    if(d.configured && !clear) $("#chatcfg").open=false;
    chatBoot();
  }finally{ $("#cfgSave").disabled=false; }
}
$("#cfgForm").onsubmit=e=>{ e.preventDefault(); chatSave(false); };
$("#cfgClear").onclick=()=>chatSave(true);
$("#cfgProvider").onchange=()=>{ $("#cfgUrl").placeholder=PLACEHOLDER[$("#cfgProvider").value]||""; };
async function chatAsk(){
  const text=$("#chatText").value.trim();
  if(!text || !cur || $("#chatGo").disabled) return;
  $("#chatGo").disabled=true; $("#chatText").value="";
  chatLine("q", text);
  const a=chatLine("a", M.chat.model ? `asking ${M.chat.model}\\u2026` : "reading\\u2026");
  try{
    const before=scriptText();            // what "undo" returns to
    const r=await fetch("api/chat?"+new URLSearchParams({text, script:before,
      mode:MODE, history:JSON.stringify(CHAT.slice(-6))}));
    const d=await r.json();
    // what was said is sent with the next request: "no, the other one" and
    // "still the same" mean nothing without it
    CHAT.push({request:text, reply:r.ok ? d.script : "# "+d.error, view:before});
    // the model's own words -- it cannot, or it was not asked about the map --
    // are an answer, not a fault: only a fault is shown as one
    if(!r.ok){
      a.textContent=String(d.error);
      if(d.choices){ a.classList.add("said"); chatPick(a, d.choices, before); return; }
      a.classList.add(d.kind==="said" ? "said" : "bad");
      return; }
    $("#scriptBox").value=d.script;
    a.textContent=d.script.trim();
    if(d.parsed) chatLine("ran", "replied by ncchat");
    if(d.by) chatLine("ran", "written by the advisor, "+d.by);
    // what the view now reads, in xarray: the transcript
    if(d.ran) chatLine("ran", d.ran.trim()).title="the data this view reads, as xarray";
    const ok=await scriptRun(d.script);
    if(ok && ANSWER){
      chatLine("q", ANSWER);
      CHAT[CHAT.length-1].reply+="# "+ANSWER+"\\n";      // a follow-up may refer to it
    }
    if(!ok){
      a.textContent+="\\n"+$("#scripthint").textContent; a.classList.add("bad"); }
  }catch(e){ a.textContent="no answer: "+e; a.classList.add("bad"); }
  finally{ $("#chatGo").disabled=false; $("#chatlog").scrollTop=1e9; }
}
$("#chatGo").onclick = chatAsk;
$("#chatAll").onclick = ()=>{ document.body.classList.toggle("allctl"); };
$("#chatText").addEventListener("keydown", e=>{
  e.stopPropagation();                 // typing is not the map's arrow keys
  if(e.key==="Enter" && !e.shiftKey){ e.preventDefault(); chatAsk(); }
});
ADDON_BOOT.push(chatBoot);
"""


def meta() -> dict:
    return settings()


def get(path: str, q: dict, viewer) -> tuple[int, dict]:
    if path != "/api/chat":
        return 404, {"error": f"no such page: {path}"}
    import json

    try:
        said = json.loads(q.get("history") or "[]")
    except ValueError:
        said = []
    try:
        return 200, ask(q.get("text", ""), viewer.describe(), q.get("script", ""),
                        history=said, viewer=viewer, mode=q.get("mode", ""))
    except ChatError as exc:
        # `kind` tells the model's own words from a fault
        offered = getattr(exc, "choices", None)
        return 400, {"error": str(exc), "kind": exc.kind,
                     **({"choices": offered} if offered else {})}


def post(path: str, given: dict) -> tuple[int, dict]:
    if path != "/api/chat/config":
        return 404, {"error": f"no such page: {path}"}
    try:
        return 200, save_settings(given)
    except ChatError as exc:
        return 400, {"error": str(exc)}
