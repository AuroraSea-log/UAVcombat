const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const base=path.resolve(__dirname,'../uavcombat3d/static');
vm.runInThisContext(fs.readFileSync(path.join(base,'params.js'),'utf8'));
vm.runInThisContext(fs.readFileSync(path.join(base,'engine.js'),'utf8'));
const e=new LocalSimulation();const initial=JSON.stringify(e.snapshot());e.reset();assert.equal(JSON.stringify(e.snapshot()),initial);
e.reset({...e.config,obstacle_count:20,obstacle_radius_min_m:60,obstacle_radius_max_m:110,obstacle_gap_m:70});assert.equal(e.obstacles.length,20);
for(const o of e.obstacles){assert(o.radius>=60&&o.radius<=110);for(const k of ['x','y','z'])assert(o[k]-o.radius>=80&&o[k]+o.radius<=e.config['arena_'+k+'_m']-80);for(const other of e.obstacles)if(o!==other)assert(dist(o,other)>o.radius+other.radius+70)}
const before=JSON.stringify(e.snapshot());assert.throws(()=>e.reset({...e.config,obstacle_radius_min_m:500}),/最小半径/);assert.equal(JSON.stringify(e.snapshot()),before);
assert.throws(()=>e.reset({...e.config,seed:NaN}));assert.throws(()=>e.reset({...e.config,obstacle_count:1.5}));
assert.throws(()=>e.reset({...e.config,arena_x_m:600,arena_y_m:600,arena_z_m:600,obstacle_count:40,obstacle_radius_min_m:100,obstacle_radius_max_m:100,obstacle_gap_m:1000}));assert.equal(JSON.stringify(e.snapshot()),before);
e.reset({...DEFAULT_CONFIG,obstacle_count:0,min_speed_mps:300,max_speed_mps:301});assert.equal(e.obstacles.length,0);assert(e.red.speed>=300&&e.red.speed<=301);
e.reset({...DEFAULT_CONFIG,obstacle_count:0,attack_range_m:50});e.red={x:1000,y:1000,z:1000,speed:100,yaw:0,pitch:0};e.blue={x:2000,y:2000,z:2000,speed:100,yaw:0,pitch:0};e.runtime.running=true;e.tick(1);assert.equal(e.step_count,8); // 2x, .25 s per step
const steps=e.step_count;e.runtime.running=false;e.tick(1);assert.equal(e.step_count,steps);
e.reset({...DEFAULT_CONFIG,obstacle_count:0});e.red={x:100,y:100,z:100,speed:100,yaw:0,pitch:0};e.blue={x:500,y:100,z:100,speed:100,yaw:Math.PI,pitch:0};assert(e.valid(e.red,e.blue));e.obstacles=[{x:300,y:100,z:100,radius:20}];assert(e.blocked());e.config.obstacle_blocks_lock=true;assert(!e.valid(e.red,e.blue));
for(let seed=0;seed<20;seed++){e.reset({...DEFAULT_CONFIG,seed});while(!e.result.done)e.step();assert(e.step_count<=e.config.max_steps);assert(Object.values(e.red).every(Number.isFinite));}
console.log('Offline engine: all checks passed (determinism, geometry, constraints, rollback, timing, LOS, 20 complete episodes).');
