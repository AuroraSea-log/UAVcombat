/* Offline educational simulation; no network or external packages. */
'use strict';
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const rad=v=>v*Math.PI/180;
const pos=u=>[u.x,u.y,u.z];
const sub=(a,b)=>a.map((v,i)=>v-b[i]);
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const norm=a=>Math.hypot(...a);
const unit=a=>{const n=norm(a);return n?a.map(v=>v/n):[1,0,0]};
const dist=(a,b)=>norm(sub(pos(a),pos(b)));
const dir=u=>[Math.cos(u.pitch)*Math.cos(u.yaw),Math.cos(u.pitch)*Math.sin(u.yaw),Math.sin(u.pitch)];
const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a));
const intersects=(a,b,o)=>{const ab=sub(pos(b),pos(a)),ac=sub(pos(o),pos(a));const t=clamp(dot(ac,ab)/(dot(ab,ab)||1),0,1);return norm(ac.map((v,i)=>v-t*ab[i]))<=o.radius};
function validateConfig(values){
 if(!values||typeof values!=="object"||Array.isArray(values))throw Error("参数文件必须是 JSON 对象");
 for(const key of Object.keys(values))if(!(key in DEFAULT_CONFIG))throw Error("未知参数："+key);
 const c={...DEFAULT_CONFIG,...values};
 for(const [key,s] of Object.entries(PARAM_SCHEMA)){
  if(s.type==='string'){if(typeof c[key]!=='string'||c[key].length>100)throw Error(s.label+'：最多100个字符');continue}
  if(s.type==='boolean'){if(typeof c[key]!=='boolean')throw Error(s.label+'：需要布尔值');continue}
  if(typeof c[key]!=='number'||!Number.isFinite(c[key])||c[key]<s.min||c[key]>s.max||(s.type==='integer'&&!Number.isInteger(c[key])))throw Error(`${s.label}：请输入 ${s.min}–${s.max} 范围内的${s.type==='integer'?'整数':'数值'}`);
 }
 if(c.obstacle_radius_min_m>c.obstacle_radius_max_m)throw Error('最小半径不能大于最大半径');
 if(c.min_speed_mps>=c.max_speed_mps)throw Error('最小速度必须小于最大速度');
 if(c.obstacle_count&&2*(c.obstacle_radius_max_m+80)>=Math.min(c.arena_x_m,c.arena_y_m,c.arena_z_m))throw Error('最大球体半径过大：需要小于最短边的一半减去80 m');
 return Object.fromEntries(Object.keys(DEFAULT_CONFIG).map(k=>[k,c[k]]));
}
class LocalSimulation{
 constructor(c=DEFAULT_CONFIG){this.runtime={running:false,playback_rate:2,target_fps:60};this.reset(c)}
 reset(values=this.config){
  const c=validateConfig(values);let seed=c.seed>>>0;
  const random=()=>{seed+=0x6D2B79F5;let t=seed;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return ((t^t>>>14)>>>0)/4294967296};
  const between=(a,b)=>a+random()*(b-a), dims=[c.arena_x_m,c.arena_y_m,c.arena_z_m], obstacles=[];
  for(let i=0;i<c.obstacle_count;i++){
   let placed=false;
   for(let j=0;j<2000;j++){
    const radius=between(c.obstacle_radius_min_m,c.obstacle_radius_max_m),m=radius+80;
    const o={x:between(m,dims[0]-m),y:between(m,dims[1]-m),z:between(m,dims[2]-m),radius};
    if(obstacles.every(p=>dist(p,o)>p.radius+radius+c.obstacle_gap_m)){obstacles.push(o);placed=true;break}
   }
   if(!placed)throw Error('无法放置指定数量的障碍物。请减小数量、半径或间距，或扩大区域。原场景已保留。');
  }
  const spawn=other=>{
   for(let i=0;i<5000;i++){
    const p=dims.map(d=>{const m=Math.min(c.spawn_margin_m,d/4);return between(m,d-m)});
    const u={x:p[0],y:p[1],z:p[2],speed:between(c.min_speed_mps,c.max_speed_mps),yaw:between(-Math.PI,Math.PI),pitch:between(-rad(Math.min(12,c.max_abs_pitch_deg)),rad(Math.min(12,c.max_abs_pitch_deg)))};
    if(obstacles.some(o=>dist(u,o)<=o.radius+c.spawn_obstacle_clearance_m))continue;
    if(other&&dist(u,other)<c.min_initial_separation_m)continue;
    return u;
   }
   throw Error('出生约束无法满足，请减小初始距离或障碍物净空。原场景已保留。');
  };
  const red=spawn(null),blue=spawn(red);
  Object.assign(this,{config:c,red,blue,obstacles,red_trail:[pos(red)],blue_trail:[pos(blue)],step_count:0,red_lock:0,blue_lock:0,result:{done:false,winner:'',reason:''}});
  this.runtime.running=false;this.lastActions=['保持','保持'];this.accumulator=0;
 }
 policy(own,target){
  const c=this.config,r=sub(pos(target),pos(own));let y=wrap(Math.atan2(r[1],r[0])-own.yaw),p=Math.atan2(r[2],Math.hypot(r[0],r[1]))-own.pitch;
  y=Math.abs(y)<rad(5)?0:Math.sign(y);p=Math.abs(p)<rad(4)?0:Math.sign(p);
  const d=dist(own,target);let a=d>c.attack_range_m*1.4?1:d<c.attack_range_m*.45?-1:0;
  const f=dir(own);
  for(const o of this.obstacles){const r=sub(pos(o),pos(own)),along=dot(r,f);if(along<=0||along>o.radius+360)continue;if(Math.sqrt(Math.max(0,dot(r,r)-along*along))-o.radius>90)continue;y=f[0]*r[1]-f[1]*r[0]>0?-1:1;p=o.z>own.z?-1:1;a=-1;break}
  if(own.z<180&&p<0)p=1;else if(own.z>c.arena_z_m-180&&p>0)p=-1;
  return[a,y,p];
 }
 advance(old,[a,y,p]){
  const c=this.config,u={...old};u.speed=clamp(u.speed+a*c.max_accel_mps2*c.dt_s,c.min_speed_mps,c.max_speed_mps);u.yaw=wrap(u.yaw+y*c.max_yaw_rate_rad_s*c.dt_s);u.pitch=clamp(u.pitch+p*c.max_pitch_rate_rad_s*c.dt_s,-rad(c.max_abs_pitch_deg),rad(c.max_abs_pitch_deg));
  const f=dir(u);['x','y','z'].forEach((k,i)=>u[k]+=u.speed*f[i]*c.dt_s);
  if(c.obstacle_bounce)for(const o of this.obstacles){if(dist(u,o)>o.radius)continue;let n=sub(pos(u),pos(o));if(norm(n)<1e-9)n=sub(pos(old),pos(o));n=unit(n);const v=dir(u),q=dot(v,n),r=v.map((x,i)=>x-2*q*n[i]);['x','y','z'].forEach((k,i)=>u[k]=o[k]+n[i]*(o.radius+1));u.yaw=Math.atan2(r[1],r[0]);u.pitch=clamp(Math.atan2(r[2],Math.hypot(r[0],r[1])),-rad(c.max_abs_pitch_deg),rad(c.max_abs_pitch_deg))}
  return u;
 }
 blocked(){return this.obstacles.some(o=>intersects(this.red,this.blue,o))}
 valid(a,b){const c=this.config,r=sub(pos(b),pos(a)),d=norm(r);return d<=c.attack_range_m&&Math.acos(clamp(dot(dir(a),unit(r)),-1,1))<=rad(c.attack_half_angle_deg)&&(!c.obstacle_blocks_lock||!this.blocked())}
 step(){
  if(this.result.done)return;const c=this.config,ra=this.policy(this.red,this.blue),ba=this.policy(this.blue,this.red);
  this.red=this.advance(this.red,ra);this.blue=this.advance(this.blue,ba);this.step_count++;
  this.lastActions=[ra,ba].map(([a,y,p])=>[a>0?'加速':a<0?'减速':'',y>0?'右转':y<0?'左转':'',p>0?'爬升':p<0?'俯冲':''].filter(Boolean).join(' + ')||'保持');
  for(const role of ['red','blue']){this[role+'_trail'].push(pos(this[role]));this[role+'_trail']=this[role+'_trail'].slice(-c.trail_length)}
  this.red_lock=this.valid(this.red,this.blue)?this.red_lock+1:0;this.blue_lock=this.valid(this.blue,this.red)?this.blue_lock+1:0;
  const outside=u=>u.x<0||u.y<0||u.z<0||u.x>c.arena_x_m||u.y>c.arena_y_m||u.z>c.arena_z_m;
  const ro=outside(this.red),bo=outside(this.blue),rh=this.red_lock>=c.lock_steps_required,bh=this.blue_lock>=c.lock_steps_required;
  const end=(winner,reason)=>{this.result={done:true,winner,reason};this.runtime.running=false};
  if(ro&&bo)end('draw','both_out_of_bounds');else if(ro)end('blue','red_out_of_bounds');else if(bo)end('red','blue_out_of_bounds');else if(rh&&bh)end('draw','simultaneous_lock');else if(rh)end('red','red_lock');else if(bh)end('blue','blue_lock');else if(c.collision_terminal&&dist(this.red,this.blue)<=c.collision_distance_m)end('draw','collision');else if(this.step_count>=c.max_steps)end('draw','timeout');
 }
 tick(seconds){if(!this.runtime.running)return;this.accumulator+=seconds*this.runtime.playback_rate;while(this.accumulator>=this.config.dt_s&&this.runtime.running){this.accumulator-=this.config.dt_s;this.step()}}
 snapshot(){return {config:{...this.config},runtime:{...this.runtime},red:this.red,blue:this.blue,obstacles:this.obstacles,red_trail:this.red_trail,blue_trail:this.blue_trail,info:{...this.result,step:this.step_count,sim_time_s:this.step_count*this.config.dt_s,distance_m:dist(this.red,this.blue),red_lock:this.red_lock,blue_lock:this.blue_lock,los_blocked:this.blocked(),red_action_name:this.lastActions[0],blue_action_name:this.lastActions[1]}}}
 request(path,body){
  if(path==='/api/config'&&body)this.reset({...this.config,...body});
  if(path==='/api/control')switch(body.action){
   case 'play':if(this.result.done)this.reset();this.runtime.running=true;break;
   case 'pause':this.runtime.running=false;break;
   case 'step':this.runtime.running=false;this.step();break;
   case 'reset':this.reset();break;
   case 'new_scene':this.reset({...this.config,seed:this.config.seed===2147483647?0:this.config.seed+1});break;
   case 'speed':this.runtime.playback_rate=clamp(body.value,.25,8);break;
   case 'fps':this.runtime.target_fps=clamp(body.value,10,240);break;
  }
  return this.snapshot();
 }
}
if(typeof module!=='undefined')module.exports={LocalSimulation,validateConfig};
