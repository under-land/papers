(()=>{
  'use strict';
  const notation={estimate_init:'c̄/n',estimate_distance:'c̄/n',show_all_init:'min x₀ − x₀′'};
  const latex={estimate_init:'\\overline{c}/n',estimate_distance:'\\overline{c}/n',show_all_init:"\\min x_0 - x_0'"};
  const factor=rule=>{const match=rule.match(/^estimate_init_x([0-9]+(?:p[0-9]+)?)$/);return match?Number(match[1].replace('p','.')):null};
  const label=rule=>factor(rule)!==null?`${factor(rule)}× estimate_init (${notation.estimate_init})`:`${rule} (${notation[rule]})`;
  function annotate(value){
    // Consume an existing annotation too, making repeated UI refreshes safe.
    return value.replace(/\bestimate_init_x[0-9]+(?:p[0-9]+)?\b/g,rule=>label(rule)).replace(/\b(estimate_init|estimate_distance|show_all_init)\b(?: \((?:c̄\/n|min x₀ − x₀′)\))?/g,(_,rule)=>label(rule));
  }
  const ns='http://www.w3.org/1998/Math/MathML';
  function element(name,text,...children){const node=document.createElementNS(ns,name);if(text)node.textContent=text;node.append(...children);return node}
  function formula(rule){
    const math=element('math');math.setAttribute('display','inline');math.setAttribute('alttext',latex[rule]);math.setAttribute('aria-label',latex[rule]);
    if(rule==='show_all_init')math.append(element('mo','min'),element('msub','',element('mi','x'),element('mn','0')),element('mo','−'),element('msubsup','',element('mi','x'),element('mn','0'),element('mo','′')));
    else{const overline=element('mover','',element('mi','c'),element('mo','¯'));overline.setAttribute('accent','true');math.append(overline,element('mo','/'),element('mi','n'))}
    return math;
  }
  function updateNotation(select){
    const rule=select.value,scaled=factor(rule),container=select.labels?.[0]||select.parentElement;
    let marker=container.querySelector('[data-threshold-notation]');
    if(!notation[rule]&&scaled===null){if(marker)marker.remove();return}
    if(marker?.dataset.thresholdNotation===rule)return;
    if(!marker){
      marker=document.createElement('span');marker.className='threshold-math-notation';
      // A wrapper keeps the existing two-row grid controls at two rows.
      if(select.parentElement===container){let caption=container.querySelector('.threshold-math-caption');if(!caption){caption=document.createElement('span');caption.className='threshold-math-caption';const text=[...container.childNodes].find(node=>node.nodeType===Node.TEXT_NODE&&node.textContent.trim());container.insertBefore(caption,container.firstChild);if(text)caption.append(text)}caption.append(marker)}
      else container.append(marker);
    }
    marker.dataset.thresholdNotation=rule;marker.replaceChildren(document.createTextNode(' · '),...(scaled===null?[]:[document.createTextNode(`${scaled}× `)]),formula(scaled===null?rule:'estimate_init'));marker.title=scaled===null?latex[rule]:`${scaled} \\times ${latex.estimate_init}`;
  }
  function refresh(){
    for(const id of ['threshold-rule','threshold-choice']){
      const select=document.getElementById(id);if(!select)continue;
      for(const option of select.options)if((notation[option.value]||factor(option.value)!==null)&&option.textContent!==label(option.value))option.textContent=label(option.value);
      const options=[...select.options],rank=option=>option.value==='estimate_init'?1:factor(option.value)!==null?factor(option.value):Infinity;
      const ordered=[...options].sort((a,b)=>rank(a)-rank(b));
      if(ordered.some((option,index)=>option!==options[index])){const selected=select.value;select.replaceChildren(...ordered);select.value=selected}
      updateNotation(select);
    }
    const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
    while(walker.nextNode()){
      const node=walker.currentNode;if(node.parentElement.closest('script,style,option,math'))continue;
      const updated=annotate(node.textContent);if(updated!==node.textContent)node.textContent=updated;
    }
    const title=annotate(document.title);if(title!==document.title)document.title=title;
  }
  function start(){
    const style=document.createElement('style');style.textContent='.threshold-math-notation{white-space:nowrap}.threshold-math-notation math{font-size:1em;vertical-align:middle}.threshold-math-caption{white-space:nowrap}';document.head.append(style);
    let pending=false;
    function schedule(){if(pending)return;pending=true;requestAnimationFrame(()=>{pending=false;refresh()})}
    refresh();new MutationObserver(schedule).observe(document.body,{childList:true,characterData:true,subtree:true});document.addEventListener('change',schedule,true);
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start,{once:true});else start();
})();
