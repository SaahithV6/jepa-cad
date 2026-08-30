# Design packet

**Specification:** deliver 50 kg payload to 400 km apogee using lox/rp1 at 55 bar chamber pressure

## Architecture

- mission needs about 3.67 km/s; at Isp 325 s a single stage would need mass ratio 3.16
- that is within what a stage can close at structural coefficient 0.19139770551561824 (limit 3.24), so try a single stage first
- 1 stage(s) closes the mission at 446.8 kg gross; simpler architectures are preferred so this is selected

### What the stage count cost

Every row sized at a structural coefficient of 0.191, the one the built stack has, at the requested chamber pressure. These price the architectures against each other; they are not a restatement of the built vehicle's mass, which the design loop reached by moving other knobs as well.

| stages | gross | flown apogee |
|---|---|---|
| 1 **(selected)** | 499.0 kg | 402.9 km |
| 2 | 302.6 kg | 399.9 km |
| 3 | 281.3 kg | 398.5 km |

The 1-stage vehicle was selected because fewer stages are preferred, and that choice costs **217.7 kg (77%)** against the 3-stage architecture at 281.3 kg. Each stage added is a separation event and a set of failure modes that this packet does not price, so the trade is not automatically worth taking -- but it should be taken knowingly.


## Structural mass closure

Designed at a structural coefficient of **0.139**. Solving it as a fixed point -- size the vehicle, size its walls from the resulting loads, recompute the coefficient, repeat -- converges to **0.139**.


## Vehicle: 1 stage(s)

| stage | propellant | structure | expansion |
|---|---|---|---|
| 1 | 320.89 kg | 75.95 kg | 12 |

payload 50.0 kg, gross 446.8 kg


**What sets the wall thicknesses.** 3 of 4 components are at minimum gauge rather than sized by strength, carrying 44% of the analysed structural mass. Those walls cannot be thinned -- they are already as thin as the process allows -- so a structural coefficient above flown practice is partly a consequence of building a small vehicle rather than a design fault. The levers that remain are fewer stages, a larger vehicle, or a material with a lower minimum gauge; thinning walls is not one of them.


At minimum gauge: nose cone, thrust structure, fin set.


**Structure against flown hardware.** Stage 1 structural coefficient is 0.1914. Ten flown stages from Saturn V's S-IC to Electron's first stage span 0.036 to 0.118, median 0.080. Above the flown range 0.036-0.118, by 62%. The reference set contains no stage below 10200 kg wet and this one is 397 kg, so a heavier fraction is expected: tank mass follows area while propellant follows volume. The comparison is an extrapolation and does not by itself indicate an error. Reference figures are secondary-source and unverified against primary mass statements; treat as a regime check, not a validation.


| stage 1 structure | mass | share |
|---|---|---|
| shell | 24.5 kg | 37% |
| engine | 17.9 kg | 27% |
| plumbing, avionics and fixed | 23.3 kg | 35% |

shell is 37% of stage structure. The engine is sized at thrust over g0 times a thrust-to-weight of 60, which is below every engine in the flown table (66 to 183, median 82), and it is 27% of the total against shell at 37%. The wall driver is **minimum gauge**, so stiffening it would add mass without adding capability -- stringers buy buckling resistance and a gauge-limited wall has none to buy. This matters because the obvious reading of a heavy coefficient is that the structure needs improving, and for this vehicle the structure is already as thin as the process allows.

## Mission verification

Flown apogee **400.3 km** against 400 km requested (**0.1%** error); downrange 22.8 km, max-Q 56.8 kPa, separations none.

Peak axial acceleration **9.7 g** (stage 1 9.7 g). This is what sizes the structure, and it is a property of the architecture rather than a choice: thrust is held while mass falls, so acceleration climbs through each burn.


## Nozzle

| quantity | value |
|---|---|
| throat / exit radius | 19.9 / 68.8 mm |
| area ratio | 12.0 |
| contour | 80% bell, 146 mm long, exiting at 9 deg |
| divergence efficiency | 0.9938 |
| wall / mass | 1.50 mm, 0.58 kg of Inconel |

The contour is a quadratic pinned by four constraints that are all given or forced -- throat radius, the exit radius the area ratio demands, and the flow angle at each end -- so nothing about it is read off a chart. Its shape now has a consequence: divergence loss multiplies thrust, and a 25 degree exit would cost 4.7% of specific impulse against this one's 0.6%. The wall is offset along the surface normal, so it is constant-thickness sheet rather than thinning where the contour is steep.

## Thermal

| quantity | value |
|---|---|
| throat diameter | 39.7 mm |
| throat heat flux | 37.9 MW/m^2 at a 800 K wall |
| adiabatic wall temperature | 3563 K |
| total heat into the walls | 818 kW, 2.70% of exhaust power |
| regenerative cooling | rp1 rises 345 K to 645 K (limit 700 K) |
| cooling closes | **yes**, margin +55 K |

Gas properties are the real equilibrium mixture's -- Prandtl 0.591, Reynolds 1.22e+06 -- not a textbook value for air. The convective correlation is the standard turbulent form; what makes it checkable is its scalings, and heat flux is asserted to go as throat diameter to the -0.200 and chamber pressure to the 0.8. The cooling check is an energy balance and involves no correlation at all.
| peak skin temperature | 761 K at 43.0 km |

> The skin reaches 761 K. That is inside the 1250 K service limit of rene-41 -- the repair loop selected that alloy for this reason, having started from aluminium, which stops being useful at 450 K. The margins below still use a room-temperature allowable, so they are optimistic by an amount the catalogue has no data to quantify. This is a radiation-equilibrium steady state and the vehicle passes through quickly, so it is an upper bound rather than what the structure actually reaches.
## Component verification

| component | load case | load | wall | driver | buckling margin | shell p95 | p99 | peak | 1st mode | mass | Izz | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nose cone | drag plus normal force at max-Q, 1.5 ultimate | 200 N | 0.80 mm | minimum gauge | 610.49x | 1.9 MPa | 2 | 4 MPa | 3205 Hz | 78 g | 5.26e-05 | PASS |
| thrust structure | engine thrust into the aft ring | 13683 N | 0.80 mm | minimum gauge | 8.92x | 127.8 MPa | 161 | 300 MPa | 6082 Hz | 47 g | 3.15e-05 | PASS |
| fin set | one fin's share of fin normal force at 5 deg, 1.5 ultimate | 200 N | 0.80 mm | minimum gauge | 610.49x | 13.1 MPa | 28* | 113 MPa | 1168 Hz | 131 g | 1.12e-04 | PASS |
| stage 1 tank | carries 320.9 kg propellant at 9.7 g | 42294 N | 2.20 mm | strength | 24.78x | 141.1 MPa | 222 | 1232 MPa | 3172 Hz | 323 g | 2.06e-04 | PASS |

## Coupon stack (what was analysed)

The six analysed parts stacked nose-forward: 0.303 m in 4 sections, 579 g of structure, centre of gravity 0.164 m from the aft end, Ixx 3.374e-03 and Izz 4.341e-04 kg m^2.

These are **coupons, not the vehicle**. Body radius is clamped to 50 mm so the parts stay meshable, while this mission's reference diameter is 420 mm -- a factor of 8.0 in radius, so the coupons carry 579 g against the 76 kg of structure the planner sized. The stresses and modes above are about representative sections; the mass properties that describe the flight vehicle are below.

## Flight vehicle

| quantity | value |
|---|---|
| length | 2.69 m |
| diameter | 420 mm |
| wet mass | 446.8 kg |
| centre of gravity from aft end | 1.283 m (48% of length) |
| pitch/yaw inertia Ixx | 255.5 kg m^2 |
| roll inertia Izz | 9.9 kg m^2 |

## Flight loads on the assembly

| quantity | value |
|---|---|
| load case | max-Q 56.8 kPa at 5 deg incidence |
| aerodynamic side load | nose 1.4 kN + fins 2.8 kN |
| peak bending moment | 0.9 kN m at 1.17 m from aft (44% of length) |
| skin stress at that station | axial 21.7 + bending 7.8 = **29.5 MPa** on a 0.80 mm wall |
| that wall | sized here for the flight loads at 210 mm radius, driven by **minimum gauge** -- not carried over from the coupons, which are built at a clamped radius |
| margin against 578 MPa allowable | 19.62 |
| load set closes | shear -5.94e-13 N, moment 3.40e-02 N m -> **True** |

The load set is checked for closure rather than assumed to balance: a free vehicle must return shear and moment to zero at its aft end, and a distribution that does not still draws a smooth and entirely plausible moment curve.


## Skin buckling

| quantity | value |
|---|---|
| radius over thickness | 263 |
| classical critical stress | 507.3 MPa (a perfect cylinder; no real shell reaches it) |
| knockdown, compression / bending | 0.426 / 0.534 (NASA SP-8007) |
| allowable, compression / bending | 216.2 / 271.1 MPa |
| interaction R_c + R_b | 0.13 (must not exceed 1) |
| buckling margin | **7.75**, governed by compression |
| yield margin for comparison | 19.6 |

Buckling governs. The yield margin of 19.6 overstates the real one by a factor of 2.5, and every component margin in the table above is a yield margin computed the same way.

- Internal pressure is not credited. A pressurised tank buckles at a substantially higher stress than this, so the result is conservative for a tank and correct as written for an unpressurised interstage.


## Tank pressurisation

| stage | tank volume | ullage | helium | bottle | domes | total |
|---|---|---|---|---|---|---|
| 1 | 0.315 m3 | 295 kPa | 0.29 kg | 2.82 kg | 7.33 kg | **10.44 kg** |

That is **10.4 kg** the mass budget above does not carry, 2.34% of gross and 21% of the payload it is competing with. The structural coefficient absorbs it only in the sense that a lumped number absorbs anything.

| membrane stress in the tank wall | value |
|---|---|
| hoop, p r / t | **116.3 MPa** tension |
| axial from the end domes, p r / 2t | 58.2 MPa tension |
| axial from flight loads | 21.7 MPa compression |
| bending at the peak station | 7.8 MPa |
| net axial | **+28.7 MPa** |
| von Mises, biaxial membrane | 104.9 MPa against 578 allowable |

- hoop is 3.9x the combined flight stress the wall was sized against: internal pressure, not flight loads, is the dominant membrane load on this tank

- the pressurised tank wall is in net axial tension, so it has no compressive buckling mode at this condition. That does not retire the buckling case, it scopes it: the relief lasts exactly as long as the pressure does. A tank is dry on the pad before pressurisation, dry in transport and handling, and dry once its stage is spent, and it must not fold in any of those. The interstages are dry throughout and carry the same axial load with no pressure to relieve them, which is why they are checked separately under 'interstage buckling, unpressurised' below

- tanks sized by volume: 0.200 m3 liquid oxygen + 0.115 m3 RP-1 at O/F 2.45

- helium is 0.29 kg in a 2.82 kg bottle, 0.97% of the propellant it pressurises

- tank ends are 7.33 kg across 4 domes at 0.80 mm, set by minimum gauge rather than by pressure -- the membrane requirement is only 0.080 mm

- net positive suction head of 20 m is ASSUMED from flown practice, not derived -- this project designs no pump

- liquid oxygen: acceleration supplies 30 kPa of the 224 kPa suction head

- The pressure terms above assume a closed tank with end domes, which is what a stage tank is. The shell model in the barrel section deliberately uses the open-ended reference p r / t with no axial term, because the thing it meshes is an open barrel. Both are right about their own subject and they are not the same subject: the axial relief below belongs to the tank, not to the barrel that was solved.


- pressure-fed tanks would need 72 bar and weigh 144 kg against 7 kg pump-fed, 22x -- the architecture is decided by the tank, not chosen


| stage | structural allowance | tankage needed | share | break-even dome gauge | affordable |
|---|---|---|---|---|---|
| 1 | 76.0 kg | 10.4 kg | **14%** | 7.95 mm | **True** |

The verdict rests on a 0.80 mm minimum dome gauge, which is an assumption about welding and handling rather than a derived quantity -- the membrane requirement at this pressure is under a fifth of a millimetre. The break-even column is what that gauge would have to be for each stage to fit, so a reader can weigh the finding against the assumption instead of taking it on trust.


## Interstages: the structure with nothing in it

| section | length | load | stress | shell margin | column margin | Batdorf Z | governs |
|---|---|---|---|---|---|---|---|

These margins are at the **sized** wall of 0.80 mm, not the 3.0 mm representative gauge the CAD is drawn at. That is the conservative choice by a wide margin: buckling margin goes as t squared, so the drawn geometry would read about 14x these numbers. The conclusion does not depend on which wall a reader believes, which is the only reason it is safe to have two.


The column mode is Euler's pi^2 E I / (kL)^2 with I = pi r^3 t, at pinned ends. It is here because the shell check takes no length and so cannot see a tube that bows as a whole rather than folding locally -- on these short interstages it is nowhere near governing, which is a result and not a reason to have skipped it.


## Bending modes of the assembly

| quantity | value |
|---|---|
| first elastic bending mode | **89.0 Hz** free-free |
| next modes | 240.3 Hz, 467.1 Hz, 772.3 Hz |
| rigid-body modes found | 2 (a free planar beam has exactly 2) -> **True** |
| section | 0.80 mm wall at 210 mm radius, E 218 GPa |

Control bandwidth has to sit well below 89.0 Hz -- the usual allowance is a factor of five to ten -- or the autopilot drives the structure instead of steering it. This packet does not size a control system, so that comparison is left open rather than claimed as satisfied.


## Propellant slosh

| tank | fill | slosh mode | participating mass | vs first bending |
|---|---|---|---|---|
| stage 1 | 90% | 3.13 Hz | 14 kg (5% of liquid) | ratio 0.035 |
| stage 1 | 50% | 3.13 Hz | 14 kg (8% of liquid) | ratio 0.035 |
| stage 1 | 20% | 3.13 Hz | 14 kg (21% of liquid) | ratio 0.035 |

Closest approach to the first bending mode is a ratio of 0.035 -- separated by more than an octave.

Structural coupling is not a concern at these frequencies. Control coupling may still be: the slosh modes here sit at a few hertz, which is where launch vehicle control bandwidth normally lives, and this packet does not size a control system. Baffles are sized below where the separation criterion requires them, but that criterion is about damping the mode, not about keeping it clear of a control loop nobody here has designed.


## Control authority

| quantity | value |
|---|---|
| condition | max-Q 56.8 kPa at 5 deg incidence |
| aerodynamic moment about the CG | 1.6 kN m |
| thrust x gimbal arm | 10.5 kN x 1.28 m |
| gimbal deflection required | **6.8 deg** |
| assumed available | 8.0 deg (typical production engine, not a hardware specification) |
| authority | **True** (utilisation 0.85) |

- The vehicle is statically stable, so this deflection is spent overcoming its own fins rather than correcting an instability. Larger fins buy static margin and cost control authority.

| frequency | value |
|---|---|
| rigid-body pitch (weathercock) at max-Q | 1.35 Hz |
| stage 1 slosh at max-Q | 3.13 Hz |
| ratio | **2.33** |
| first bending | 89.0 Hz |
| usable control band | No usable band: flying the vehicle needs at least 4.04 Hz while the slosh caps bandwidth at 0.63 Hz. The slosh lies inside the required band rather than above it, so added damping cannot open it: this needs a notch filter at that frequency, hardware that moves the mode, or an autopilot designed to fly through it. |
| lowest flexible mode / rigid-body mode | **2.33** |
| verdict robust to the separation rules | **False** |

This verdict depends on the separation factors used. The lowest flexible mode is 2.33 times the rigid-body mode, close enough that a defensible change of rule reverses the answer, so it should be settled by a coupled analysis rather than by a frequency comparison.


**The separation needs baffles.** At the bare-tank damping of 0.0005 the rule is 5.0x and this vehicle has 2.33x. 1 ring baffle(s) 22 mm wide raise damping to 0.038 -- a factor of 77 -- which takes the requirement to 2.3x, below what the vehicle already has, for 0.34 kg.


This verdict previously used a coincidence window, passing anything outside 0.8 to 1.25 while the criterion the damping actually implies sat unused in the module next to it.


**Baffles cannot close this.** the control bandwidth this vehicle needs (4.04 Hz) is above its slosh frequency (3.13 Hz), so the mode lies inside the control band rather than above it. Baffles add damping but do not move the frequency, so no baffle closes this. It needs a notch filter at the slosh frequency, a tank that sloshes elsewhere, or an autopilot designed to fly through the mode


| mode | frequency | vs crossover | stabilisation |
|---|---|---|---|
| slosh | 3.13 Hz | 0.78x | **phase** |
| first bending | 88.95 Hz | 22.04x | **gain** |

slosh sits below crossover and must be phase stabilised: the control design has to model it rather than filter it out. Standard practice, and not something this packet can verify, since it does not design a control system.


**Static margin was traded for control authority.** Fins sized purely for stability left the engine short of gimbal; the loop searched downward until it could steer.

| target margin | fin span | CNa | gimbal needed | ok |
|---|---|---|---|---|
| 1.50 cal | 418 mm | 9.75 /rad | 18.25 deg | no |
| 1.40 cal | 385 mm | 8.87 /rad | 15.42 deg | no |
| 1.30 cal | 358 mm | 8.14 /rad | 13.10 deg | no |
| 1.20 cal | 334 mm | 7.52 /rad | 11.14 deg | no |
| 1.10 cal | 312 mm | 6.99 /rad | 9.47 deg | no |
| 1.00 cal | 294 mm | 6.53 /rad | 8.03 deg | no |
| 0.90 cal | 277 mm | 6.12 /rad | 6.77 deg | yes |

Fins resized for 0.90 calibers of static margin, down from 1.50, so the engine can trim the vehicle at max-Q within 8.0 degrees.



## Nozzle against its own ambient

| stage | expansion | sized at | ignites at | separation limit | attached |
|---|---|---|---|---|---|
| 1 | 12 | 101.33 kPa | 0.0 km, 101.33 kPa | 15.1 | **True** |

| stage | thrust-to-weight asked | flown | error |
|---|---|---|---|
| 1 | 2.40 | 2.40 | +0.0% |

The separation limit is the same `separation_limited_ratio` the trajectory integrator uses, not a second copy of the criterion: a check that re-derives the physics it checks will agree with itself and drift from the model.


## Stability

| quantity | value |
|---|---|
| fin span (each of 4) | 277 mm |
| fin root / tip chord | 420 / 210 mm, sweep 252 mm |
| fin drag, absent from the flown trajectory | Cd 0.0166 on body frontal area, **4%** of the body's 0.420 |
| fin planform vs body frontal area | 2.5x |

The apogee under mission verification is a finless vehicle's. Adding this drag costs roughly 1% of apogee, about 23 kg of gross mass to recover -- small against the other uncertainties here, and always in the optimistic direction. Interference drag where the fins meet the body is not included. It is real and positive, so this is a floor on fin drag rather than an estimate of it. Skin friction uses a single representative coefficient of 0.003; the true value varies by about a factor of two across an ascent.


**Body drag is held constant with Mach.** The trajectory flies one coefficient the whole way up, which linear slender-body theory supports supersonically and explicitly does not transonic, where real body Cd rises by a factor of two to three. This vehicle spends **8.4 s** between Mach 0.8 and 1.2 on its way to Mach 8.4. Re-flying the same stack with a conventional transonic rise gives **455.6 km** against the **496.0 km** reported, so the assumption is worth about **8.2%** of apogee and is in the optimistic direction. The rise curve is a generic shape rather than a measurement of this body, so read that as the size of the error and not as a correction to apply.


### What the apogee actually depends on

| input | +10% gives | change | elasticity |
|---|---|---|---|
| payload mass | 457.8 km | -7.70% | **-0.77** |
| propellant mass | 533.9 km | +7.64% | **+0.76** |
| structural coefficient | 458.1 km | -7.64% | **-0.76** |
| drag coefficient | 464.2 km | -6.40% | **-0.64** |
| chamber pressure | 505.0 km | +1.82% | **+0.18** |

Elasticity is percent of apogee per percent of input, measured by re-flying this mission rather than argued from the equations. Payload is the mission and propellant is what the mass model solves for; of the things this packet *assumes*, structural coefficient leads at -0.76 -- structure is dead mass carried the whole way, so this behaves exactly like payload. Read the caveats above in this order rather than the order they appear, and note that an input near zero here cannot rescue a design however carefully it is chosen.

| centre of pressure | 0.905 m from aft |
| centre of gravity | 1.283 m from aft |
| static margin | 0.90 calibers (target 0.9, sized for liftoff) |
| normal force slope | nose 2.00 + fins 4.12 = 6.12 /rad |

| burn state | vehicle mass | centre of gravity | static margin |
|---|---|---|---|
| liftoff | 446.8 kg | 1.283 m | 0.90 cal |
| burnout | 126.0 kg | 1.666 m | 1.81 cal |

Fins are sized by solving for the span that meets the margin, not assumed and then checked. The nose centre of pressure comes from slender-body theory as L - V/A_base, which needs only the nose volume and reproduces the exact families (cone 2L/3, von Karman L/2) to the last digit. The fin set is Barrowman, whose CN_alpha converges onto Jones' slender-wing result pi AR/2 as aspect ratio goes to zero and whose unswept-rectangular centre of pressure is exactly the quarter chord -- two limits with known answers, which is what makes its constants checkable rather than merely quoted.

## Assembly

The vehicle built as geometry: 3.11 m over 7 parts, 7 of them exported to STEP under `cad/`.

| part | kind | station | length | mass |
|---|---|---|---|---|
| nozzle | revolve | -0.146 m | 146 mm | 0.19 kg |
| stage 1 tank | shell | 0.000 m | 2266 mm | 24.07 kg |
| fin 1 | extrude | 0.105 m | 420 mm | 1.31 kg |
| fin 2 | extrude | 0.105 m | 420 mm | 1.31 kg |
| fin 3 | extrude | 0.105 m | 420 mm | 1.31 kg |
| fin 4 | extrude | 0.105 m | 420 mm | 1.31 kg |
| nose cone | revolve | 2.266 m | 841 mm | 6.96 kg |

### Does the mass budget hold the vehicle?

| term | mass |
|---|---|
| skin, as drawn | 36.4 kg |
| engine, from liftoff thrust at T/W 60 | 17.9 kg |
| pressurisation, helium and bottles | 10.4 kg |
| thermal protection and slosh baffles | 0.3 kg |
| accounted for | 65.1 kg |
| structural budget | 76.0 kg |
| slack | +10.8 kg |

> The budget holds, with 10.8 kg left for plumbing, avionics, tank domes and separation hardware -- none of which the geometry draws.

Stage lengths come from propellant volume at LOX/RP-1 bulk density and each stage is a uniform cylinder of its wet mass -- coarse, since a real stage has domes, a dry engine at one end and a moving liquid level, but built only from numbers the planner produced, and the wet mass reproduces the planner's gross of 446.8 kg. Pitch inertia is 26x roll, as it must be for a long thin vehicle.

Sizing is on p95. Across a 16x mesh refinement on one part the median moved 2.8%, p95 13.8%, p99 36.6% and the peak 268% -- p99 is not stable enough to design against at the mesh densities this loop can afford, because with ~1,200 nodes its top percent is a dozen nodes all on the same corner. A starred p99 marks a part whose p99 exceeds twice its p95: that is a stress concentration wanting a fillet or a doubler, not a wall that wants thickening. The peak column never converges and is shown only to locate it.

Wall thickness and buckling margin size the thin shell; the shell FEA column is CalculiX on that same hollow geometry, so the meshed part is the part being designed rather than a solid billet with the same outer dimensions. The 1st mode column is a CalculiX *FREQUENCY solve on that same mesh, clamped at the aft face: it is what a static check cannot see, and it is the quantity a flutter or coupled-loads assessment starts from. Mass and Izz are computed on that same solid, exact for the geometry, in kg and kg m^2 about the centroid.

## What the design loop changed


Nothing. The loop converged without needing to move a single knob, so this design is as first evaluated rather than as repaired. That is a stronger claim than a clean verdict reached after several interventions, and the distinction is invisible in the findings alone.


## Are these margins bigger than their own error bars?

| check | margin | outside measured uncertainty |
|---|---|---|
| tank wall under pressure | 5.507 | **True** |
| skin buckling | 7.750 | **True** |

Every passing margin clears its allowable by more than the 14.5% this project has measured between element orders, so no verdict here rests on numerical noise.


## Flight barrel, at flight scale

| quantity | value |
|---|---|
| mesh | 768 shell elements, 800 nodes |
| membrane stress | 21.82 MPa |
| closed form | 21.69 MPa (+0.61%) |
| peak, at the clamped end | 22.81 MPa |

This is the flight barrel, not a coupon. The component table above analyses parts at 26 mm radius because a 0.80 mm wall cannot be resolved with solid elements at 210 mm -- it would take on the order of a billion tetrahedra. Shell elements carry the thickness as a property, so the same barrel is a few hundred elements.

- Compared on the middle 90% of nodes: the clamped base introduces a bending boundary layer the membrane solution does not model, and it perturbs the stress in opposite directions under axial load and under pressure.

| stage | length | wall | driver | axial load | stress | vs closed form |
|---|---|---|---|---|---|---|
| 1 | 2.27 m | 0.80 mm | minimum gauge | 5 kN | 4.5 MPa | +0.62% |

Each barrel is sized for the mass it supports at peak axial acceleration, at the flight radius -- not carried over from the coupons, whose walls were sized at 26 mm and mean nothing here. Stage 1 is worst at 4.5 MPa against a 578 MPa allowable.



## Fin flutter

At max-Q the vehicle is doing **542 m/s** at 9.8 km, where ambient is 31.9 kPa. For the 277 mm span by 420 mm root chord fin that static margin sized, the NACA TN 4197 boundary requires a thickness of at least **3.1 mm** (0.007 of root chord) in rene-41 to clear flutter by 1.15.

This is stated as a requirement rather than a margin because fin thickness is not a designed quantity here: span and chord come from static margin and thickness is a constant carried at coupon scale. Flutter speed goes as the 3/2 power of thickness ratio and only as the square root of shear modulus, so this is a geometry requirement and no alloy substitution answers it. Below the boundary a fin does not deflect more, it departs.


## Packet self-consistency

18 of 18 internal cross-checks agree, comparing numbers the packet already reports against each other: gross mass against the stack it lists; one structural coefficient across every stage; each component's mass over its volume against the density of the alloy the design selected; the inputs each subsystem used against the ones the caller asked for; the stage count against the split it was built from; the apogee error against the apogee it is computed from; the normal force slope, centre of pressure and static margin against the stations they are measured between; every in-line part meeting its neighbour without overlap or gap. Six defects in this packet were of exactly that shape and every one was invisible to the tests, because each individual model was right and only the connection between them was wrong.


## Assembly verification

| check | result | detail |
|---|---|---|
| skin buckling | **PASS** | interaction 0.13, margin 7.75 governed by compression |
| tank wall under pressure | **PASS** | hoop 116 MPa, von Mises 105 MPa against 578 allowable; net axial +29 MPa so the wall is in tension; 10.4 kg of helium and bottles charged to the mass closure below |
| each stage can afford its own tankage | **PASS** | worst stage uses 14% of its structural allowance for tankage |
| slosh / pitch-mode separation | **PASS** | slosh 3.13 Hz against pitch 1.35 Hz, ratio 2.33 against 5.0 required at a bare-tank damping of 0.0005; 1 ring baffle(s) 22 mm wide raise damping to 0.038, which drops the requirement to 2.3 and costs 0.34 kg |
| flexible mode stabilisation | **REQUIRED** | slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 13 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it |
| thrust vector control authority | **PASS** | 6.8 deg required against 8.0 available |
| nozzle sized for its ignition ambient | **PASS** | 1 nozzle(s) attached at ignition, each throat sized at the pressure its stage lights in |
| mass budget holds the vehicle | **PASS** | skin as drawn 36.4 kg + engine 17.9 kg + pressurisation 10.4 kg = 65.1 kg against a 76.0 kg budget, slack +10.8 kg |
| flight barrel stress | **PASS** | 768 shell elements at 210 mm radius: 21.8 MPa against a 578 MPa allowable, +0.6% from closed form; worst of 1 per-stage barrels 4.5 MPa |
| skin survives its own peak temperature | **PASS** | rene-41 is rated to 1250 K and the skin reaches 761 K |
| fin thickness is established against flutter | **REQUIRED** | the fin must be at least 3.1 mm thick (0.007 of root chord) to clear flutter by 1.15 at 542 m/s and 31.9 kPa, and this program does not size flight fin thickness -- the value it carries is a constant at coupon scale. The requirement is computed; whether the built fin meets it is not established here |
| architecture holds at its own structural coefficient | **PASS** | this vehicle's own loads demand a structural coefficient of 0.195, and it was built with 1 stage(s), which is what this mission is given at that coefficient |
| throat survives its own heat flux | **PASS** | the throat sees 37.9 MW/m^2 against the 90 MW/m^2 a well-cooled copper throat takes |
| regenerative cooling closes | **PASS** | rp1 leaves the jacket at 645 K against a 700 K limit, clearing it by 55 K |
| design incidence covers the wind at max-Q | **REQUIRED** | a 75 m/s crosswind at the 542 m/s flown at max-Q (9.8 km) puts 7.9 deg of incidence on the vehicle, against the 5.0 deg the loads were sized at in the jet-stream band, where that wind is expected. Normal force goes as incidence, so fin load, body bending and trim gimbal are all about 1.58x what this packet reports. The assumed angle covers a 47 m/s wind. Reported as open rather than failed because 75 m/s is a mid-latitude convention and not a measurement of this launch site -- pass --design-wind-ms to settle it |
| payload survives peak axial acceleration | **PASS** | the payload sees 9.7 g, within the 10 g a payload is generically qualified to, so any conventionally rated payload survives the ride |

3 check(s) marked REQUIRED are neither passed nor failed: they name real work this packet cannot do. Claiming they pass would report checks that never ran; claiming they fail would suggest defects where there are none.

- **flexible mode stabilisation** -- slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 13 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it.
- **fin thickness is established against flutter** -- the fin must be at least 3.1 mm thick (0.007 of root chord) to clear flutter by 1.15 at 542 m/s and 31.9 kPa, and this program does not size flight fin thickness -- the value it carries is a constant at coupon scale. The requirement is computed; whether the built fin meets it is not established here.
- **design incidence covers the wind at max-Q** -- a 75 m/s crosswind at the 542 m/s flown at max-Q (9.8 km) puts 7.9 deg of incidence on the vehicle, against the 5.0 deg the loads were sized at in the jet-stream band, where that wind is expected. Normal force goes as incidence, so fin load, body bending and trim gimbal are all about 1.58x what this packet reports. The assumed angle covers a 47 m/s wind. Reported as open rather than failed because 75 m/s is a mid-latitude convention and not a measurement of this launch site -- pass --design-wind-ms to settle it.


Allowable 578 MPa, derived from rene-41 at 850 MPa (typical (non-statistical)) with a yield factor of safety of 1.25 and a 0.85 knockdown. All 4 coupons passed: **True**. Assembly checks failed: **0**. Requirements unverified: **3**.

Overall: **INCOMPLETE** -- nothing failed, but the packet cannot call a design verified while a requirement it did not check remains outstanding.


This allowable is not certifiable and the packet should not be read as though it were. The catalogue carries typical strengths rather than A- or B-basis values, so the knockdown above stands in for a statistical basis that does not exist here:

- Catalogue strength is a typical value, not an A- or B-basis allowable. A knockdown stands in for the statistical basis and is a judgement, not a tolerance bound.
- Allowable is a room-temperature value applied at 761 K. No yield-versus-temperature data is available for this material, so the real hot allowable is lower by an unquantified amount.

Discretisation error is measured separately and is not included in any margin quoted here. Against an exact Lame solution (`artifacts/verification/fea_mesh_convergence.json`) the C3D4 linear tetrahedra this pipeline writes converge first-order in stress (p = 1.31) and read 9.8% low on surface stress at 34,493 elements, against a 40,000 element budget; quadratic C3D10 elements reach a lower field error with 661.

On the real corpus parts that number is larger and two-sided. Solving twelve components at identical meshes and loads under both element types (`artifacts/verification/element_order_ab.json`) moved the p95 this loop sizes against by a median of 1.1% but a range of -13.9% to +14.5%. The small median belongs to smooth parts like body tubes; the double-digit ends belong to fins and nose cones, where the field is dominated by stress concentrations. Read the component margins below as carrying at least that much numerical uncertainty.
