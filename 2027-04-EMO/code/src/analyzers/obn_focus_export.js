// The parent popup controls send commands to its current internal-view iframe.
// The iframe owns the graph, settings, and export; no iframe DOM access is used.
(()=>{
  'use strict';
  const config=__FOCUS_EXPORT_CONFIG__,formats=['png','svg','pdf'];
  const fontChoices=[1,1.25,1.5,1.75,2,2.25,2.5,2.75,3],fontKey='alice.obn_flat.comparison_font_scale';
  let fontScale=1;
  try{const stored=Number(sessionStorage.getItem(fontKey));if(fontChoices.includes(stored))fontScale=stored}catch{}
  if(typeof comparisonFontScale!=='undefined')fontScale=comparisonFontScale;
  const requested=Number(new URL(location.href).searchParams.get('fontScale'));if(fontChoices.includes(requested))fontScale=requested;
  const fontControls=[];
  function rememberFont(value){
    value=Number(value);if(!fontChoices.includes(value))return;
    fontScale=value;for(const select of fontControls)select.value=String(value);
    if(typeof comparisonFontScale!=='undefined')comparisonFontScale=value;
    try{sessionStorage.setItem(fontKey,String(value))}catch{}
  }
  rememberFont(fontScale);
  const style=document.createElement('style');
  style.textContent='.focus-export-actions{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-left:auto}.focus-export-actions label{display:flex;align-items:center;gap:6px;white-space:nowrap;font:12px system-ui}.focus-export-actions select{width:auto;padding:4px}.focus-export-status{font:12px system-ui;color:#52667f}.focus-export-status:empty{display:none}.sidebar-top:has(.focus-export-actions){flex-wrap:wrap;gap:8px}';
  document.head.append(style);
  function controls(container,before,handler,onFont){
    const group=document.createElement('div');group.className='focus-export-actions';
    const label=document.createElement('label');label.textContent='Figure font size';
    const select=document.createElement('select');select.dataset.focusFontScale='';
    for(const value of fontChoices){const option=document.createElement('option');option.value=value;option.textContent=`${value}em`;select.append(option)}
    select.value=String(fontScale);fontControls.push(select);label.append(select);group.append(label);
    select.addEventListener('change',()=>{rememberFont(select.value);onFont();if(window.parent!==window)window.parent.postMessage({type:'alice.obn_flat.comparison_font_scale',value:fontScale},'*')});
    const status=document.createElement('span');status.className='focus-export-status';status.setAttribute('role','status');group.append(status);
    const buttons=formats.map(format=>{const button=document.createElement('button');button.type='button';button.textContent=`Save ${format.toUpperCase()}`;button.dataset.focusExport=format;button.title='Download only the internal graph, axes and colour scale with the current display settings';button.disabled=true;button.addEventListener('click',()=>handler(format));group.append(button);return button});
    container.insertBefore(group,before);
    return {set(ready,busy=false,error=''){select.disabled=busy;for(const button of buttons)button.disabled=!ready||busy;status.textContent=error||(busy?'Preparing download…':'')}};
  }
  const frame=document.getElementById('drilldown-frame'),dialog=document.getElementById('drilldown-dialog');
  if(frame&&dialog){
    const ui=controls(dialog.querySelector('.comparison-head'),document.getElementById('close-drilldown'),format=>{ui.set(true,true);frame.contentWindow.postMessage({type:'alice.obn_flat.focus_export',format,fontScale},'*')},()=>frame.contentWindow.postMessage({type:'alice.obn_flat.focus_font_scale',value:fontScale},'*'));
    frame.addEventListener('load',()=>{ui.set(false);if(frame.getAttribute('src')&&frame.getAttribute('src')!=='about:blank')frame.contentWindow.postMessage({type:'alice.obn_flat.focus_export_query',fontScale},'*')});
    dialog.addEventListener('close',()=>ui.set(false));
    window.addEventListener('message',event=>{if(event.source!==frame.contentWindow||event.data?.type!=='alice.obn_flat.focus_export_state')return;if(event.data.fontScale!==fontScale)frame.contentWindow.postMessage({type:'alice.obn_flat.focus_font_scale',value:fontScale},'*');ui.set(!!event.data.ready,!!event.data.busy,String(event.data.error||''))});
  }
  window.addEventListener('message',event=>{
    const type=event.data?.type;
    if((type==='alice.obn_flat.restore_font_scale'&&event.source===window.parent)||(type==='alice.obn_flat.comparison_font_scale'&&event.source===document.getElementById('comparison-frame')?.contentWindow)){
      rememberFont(event.data.value);
      if(frame&&dialog?.open)frame.contentWindow.postMessage({type:'alice.obn_flat.focus_font_scale',value:fontScale},'*');
    }
  });
  if(!config.internal)return;
  // In the popup the parent header has the buttons. Also support opening an
  // internal HTML file directly, without the surrounding explorer.
  document.getElementById('comparison-button').hidden=true;
  document.getElementById('save-plain-png').hidden=true;
  let localUi=null,busy=false,pdfLibraries=null,ready=false;
  if(window.parent===window)localUi=controls(document.querySelector('.sidebar-top'),null,exportFocus,()=>{if(ready)previewTypography()});
  function notify(error=''){
    if(localUi)localUi.set(ready,busy,error);
    if(window.parent!==window)window.parent.postMessage({type:'alice.obn_flat.focus_export_state',ready,busy,error,fontScale},'*');
  }
  function loadScript(filename){return new Promise((resolve,reject)=>{const script=document.createElement('script');script.src=new URL(config.assetBase+filename,location.href).href;script.onload=resolve;script.onerror=()=>{script.remove();reject(Error('Could not load the bundled export assets. Keep the viewer and its obn_export_assets folder together.'))};document.head.append(script)})}
  async function ensurePdfLibraries(){
    if(!pdfLibraries)pdfLibraries=(async()=>{if(!window.jspdf?.jsPDF)await loadScript('jspdf-4.2.1.umd.min.js');if(!window.jspdf.jsPDF.API.svg)await loadScript('svg2pdf-2.9.0.umd.min.js');if(!window.opentype)await loadScript('opentype-2.0.0.min.js');if(typeof svgFigurePdf==='undefined')await loadScript('obn_comparison_svg.js')})().catch(error=>{pdfLibraries=null;throw error});
    return pdfLibraries;
  }
  // Match comparison text sizes relative to the fixed plot width. Margins,
  // rather than scientific graph coordinates, expand when text is enlarged.
  const tickSize=34*820/1630,labelSize=43*820/1630;
  const measure=document.createElement('canvas').getContext('2d');
  function attributes(element,values){for(const [key,value] of Object.entries(values))element.setAttribute(key,String(value))}
  function typography(figure){
    const scale=fontScale,tick=tickSize*scale,label=labelSize*scale;
    function width(text,size=tick,weight=400){measure.font=`${weight} ${size}px "Computer Modern"`;return measure.measureText(text.textContent).width}
    for(const text of figure.querySelectorAll('text')){
      const axis=text.classList.contains('axis-label')||text.id==='focus-color-label';
      const size=axis?label:tick,weight=axis?700:400;
      attributes(text,{'font-family':'Computer Modern','font-size':size,'font-weight':weight,fill:'#52667f','data-text-width':width(text,size,weight)});
      text.style.fontFamily='"Computer Modern"';text.style.fontSize=`${size}px`;text.style.fontWeight=weight;
    }
    const byId=id=>figure.querySelector('#'+id),position=(id,x,y)=>attributes(byId(id),{x,y});
    position('x-min',90,655+25*scale);position('x-max',910,655+25*scale);
    position('y-min',90-8*scale,655);position('y-max',90-8*scale,75+tick*.3);
    position('x-axis',500,655+(25+labelSize+10)*scale);
    const axisX=90-8*scale-Math.max(width(byId('y-min')),width(byId('y-max')))-label-12*scale;
    position('y-axis',axisX,365);byId('y-axis').setAttribute('transform',`rotate(-90 ${axisX} 365)`);
    if(byId('focus-color-high')){
      position('focus-color-high',1000+10*scale,75+tick*.3);position('focus-color-low',1000+10*scale,655);
      const legendX=1000+10*scale+Math.max(width(byId('focus-color-high')),width(byId('focus-color-low')))+label+12*scale;
      position('focus-color-label',legendX,365);byId('focus-color-label').setAttribute('transform',`rotate(-90 ${legendX} 365)`);
    }
    figure.dataset.fontScale=scale;
  }
  function fit(figure,background=null){
    // getBBox needs an attached SVG. The white background is excluded from
    // measurement so even large rotated labels receive sufficient margins.
    if(background)background.remove();
    const detached=!figure.isConnected;
    if(detached){figure.style.position='absolute';figure.style.left='-100000px';document.body.append(figure)}
    const box=figure.getBBox(),pad=20,minX=Math.min(70,box.x-pad),minY=Math.min(55,box.y-pad);
    const width=Math.ceil(Math.max(930,box.x+box.width+pad)-minX),height=Math.ceil(Math.max(675,box.y+box.height+pad)-minY);
    attributes(figure,{viewBox:`${minX} ${minY} ${width} ${height}`,width,height});
    if(detached){figure.remove();figure.removeAttribute('style')}
    if(background){attributes(background,{x:minX,y:minY,width,height});figure.insertBefore(background,figure.firstChild)}
  }
  function previewTypography(){const graph=document.getElementById('graph');typography(graph);fit(graph)}
  async function prepareTypography(){
    await loadScript('computer-modern.js');
    const css=document.createElement('style');css.id='comparison-fonts';css.textContent=window.ALICE_OBN_EXPORT_FONT_CSS;document.head.append(css);
    const loaded=await Promise.all([document.fonts.load('400 20px "Computer Modern"'),document.fonts.load('700 20px "Computer Modern"')]);
    if(loaded.some(faces=>!faces.length))throw Error('Could not load the bundled Computer Modern fonts.');
    ready=true;previewTypography();notify();
  }
  function focusFigureSvg(){
    const figure=plainFigureSvg();
    const legend=Array.from(figure.children).filter(item=>item.tagName==='text'&&!item.id);
    ['focus-color-high','focus-color-low','focus-color-label'].forEach((id,index)=>legend[index].id=id);
    figure.querySelector('style').textContent=window.ALICE_OBN_EXPORT_FONT_CSS;
    for(const edge of figure.querySelectorAll('.edge'))attributes(edge,{fill:'none',stroke:'#536780'});
    attributes(figure.querySelector('.plot-frame'),{fill:'none',stroke:'#91a3b8','stroke-width':1.2});
    typography(figure);
    // Numeric coordinates also keep the PDF converter's gradient direction
    // identical to the SVG renderer's colour scale.
    const gradient=figure.querySelector('#export-color-scale');
    for(const [key,value] of Object.entries({gradientUnits:'userSpaceOnUse',x1:970,y1:655,x2:970,y2:75}))gradient.setAttribute(key,value);
    // Expand the user-space arrow markers to ordinary paths. This preserves
    // their seven-unit size in PDF converters that scale SVG markers by the
    // stroke width despite markerUnits="userSpaceOnUse".
    for(const edge of figure.querySelectorAll('.edge[marker-end]')){
      const length=edge.getTotalLength(),tip=edge.getPointAtLength(length),before=edge.getPointAtLength(Math.max(0,length-.01));
      const angle=Math.atan2(tip.y-before.y,tip.x-before.x),ux=Math.cos(angle),uy=Math.sin(angle);
      const arrow=document.createElementNS('http://www.w3.org/2000/svg','path');
      arrow.setAttribute('d',`M ${tip.x} ${tip.y} L ${tip.x-7*ux-3.5*uy} ${tip.y-7*uy+3.5*ux} L ${tip.x-7*ux+3.5*uy} ${tip.y-7*uy-3.5*ux} Z`);
      arrow.setAttribute('fill','#536780');arrow.setAttribute('stroke','none');arrow.setAttribute('opacity',edge.getAttribute('opacity')||'1');edge.after(arrow);edge.removeAttribute('marker-end');
    }
    for(const target of figure.querySelectorAll('.drilldown-target'))target.remove();
    const background=Array.from(figure.children).find(item=>item.tagName==='rect'&&!item.classList.contains('plot-frame'));
    fit(figure,background);return figure;
  }
  function pngBlob(figure){return new Promise((resolve,reject)=>{
    const url=URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(figure)],{type:'image/svg+xml;charset=utf-8'})),image=new Image();
    image.onload=()=>{URL.revokeObjectURL(url);try{const canvas=document.createElement('canvas');canvas.width=Number(figure.getAttribute('width'))*3;canvas.height=Number(figure.getAttribute('height'))*3;canvas.getContext('2d').drawImage(image,0,0,canvas.width,canvas.height);canvas.toBlob(blob=>blob?resolve(blob):reject(Error('PNG export failed.')),'image/png')}catch(error){reject(error)}};
    image.onerror=()=>{URL.revokeObjectURL(url);reject(Error('Could not render the graph for PNG export.'))};image.src=url;
  })}
  async function pdfBlob(figure){
    await ensurePdfLibraries();
    return svgFigurePdf(figure);
  }
  async function exportFocus(format){
    if(!ready||busy||!formats.includes(format))return;
    busy=true;notify();
    try{
      const figure=focusFigureSvg(),slug=value=>String(value).replace(/[^a-z0-9_-]+/gi,'_');
      const filename=[DATA.experiment||'experiment',DATA.flavor,DATA.distance,DATA.threshold_rule||'default',DATA.parent_spot_id||'roundel','internal',`font${fontScale.toFixed(2).replace('.','p')}`].map(slug).join('__')+'.'+format;
      const blob=format==='png'?await pngBlob(figure):format==='pdf'?await pdfBlob(figure):new Blob([new XMLSerializer().serializeToString(figure)],{type:'image/svg+xml;charset=utf-8'});
      const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=filename;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
      busy=false;notify();
    }catch(error){busy=false;notify(error.message||'Export failed. Please try again.');console.error(error)}
  }
  window.addEventListener('message',event=>{
    if(event.source!==window.parent)return;
    if(event.data?.type==='alice.obn_flat.focus_font_scale'||event.data?.type==='alice.obn_flat.focus_export_query'||event.data?.type==='alice.obn_flat.focus_export'){
      if(!busy){rememberFont(event.data.value??event.data.fontScale);if(ready)previewTypography()}
      notify();
    }
    if(event.data?.type==='alice.obn_flat.focus_export')exportFocus(event.data.format);
  });
  document.getElementById('threshold-choice')?.addEventListener('change',event=>{
    const choice=(DATA.threshold_choices||[]).find(item=>item.rule===event.target.value);if(!choice)return;
    event.stopImmediatePropagation();
    const url=new URL(choice.html,location.href);
    for(const [key,value] of Object.entries({spotScale:state.spotScale,lineScale:state.lineScale,showLines:state.showLines?'1':'0',colorMode:state.colorMode,fontScale}))url.searchParams.set(key,String(value));
    location.href=url.href;
  },true);
  notify();prepareTypography().catch(error=>{notify(error.message);console.error(error)});
})();
