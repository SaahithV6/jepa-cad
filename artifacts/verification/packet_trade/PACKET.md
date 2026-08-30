# Design packet

**Specification:** deliver 10 kg payload to 400 km apogee using lox/rp1 at 55 bar chamber pressure

## Architecture

- mission needs about 3.67 km/s; at Isp 325 s a single stage would need mass ratio 3.16
- that exceeds the 2.04 a stage can close, so at least 2 stages are required
- 2 stage(s) closes the mission at 127.5 kg gross; simpler architectures are preferred so this is selected

### What the stage count cost

Every row sized at a structural coefficient of 0.304, the one the built stack has, at the requested chamber pressure. These price the architectures against each other; they are not a restatement of the built vehicle's mass, which the design loop reached by moving other knobs as well.

| stages | gross | flown apogee |
|---|---|---|
| 1 | 2,362.4 kg | 399.7 km |
| 2 **(selected)** | 143.4 kg | 398.9 km |
| 3 | 107.9 kg | 399.1 km |

The 2-stage vehicle was selected because fewer stages are preferred, and that choice costs **35.5 kg (33%)** against the 3-stage architecture at 107.9 kg. Each stage added is a separation event and a set of failure modes that this packet does not price, so the trade is not automatically worth taking -- but it should be taken knowingly.


## Structural mass closure

Designed at a structural coefficient of **0.259**. Solving it as a fixed point -- size the vehicle, size its walls from the resulting loads, recompute the coefficient, repeat -- converges to **0.259**.


## Vehicle: 2 stage(s)

| stage | propellant | structure | expansion |
|---|---|---|---|
| 1 | 60.52 kg | 26.42 kg | 12 |
| 2 | 21.26 kg | 9.28 kg | 30 |

payload 10.0 kg, gross 127.5 kg


**What sets the wall thicknesses.** 6 of 6 components are at minimum gauge rather than sized by strength, carrying 100% of the analysed structural mass. Those walls cannot be thinned -- they are already as thin as the process allows -- so a structural coefficient above flown practice is partly a consequence of building a small vehicle rather than a design fault. The levers that remain are fewer stages, a larger vehicle, or a material with a lower minimum gauge; thinning walls is not one of them.


At minimum gauge: nose cone, thrust structure, fin set, stage 1 tank, interstage 1/2, stage 2 tank.


**Structure against flown hardware.** Stage 1 structural coefficient is 0.3039. Ten flown stages from Saturn V's S-IC to Electron's first stage span 0.036 to 0.118, median 0.080. Above the flown range 0.036-0.118, by 157%. The reference set contains no stage below 10200 kg wet and this one is 87 kg, so a heavier fraction is expected: tank mass follows area while propellant follows volume. The comparison is an extrapolation and does not by itself indicate an error. Reference figures are secondary-source and unverified against primary mass statements; treat as a regime check, not a validation.


| stage 1 structure | mass | share |
|---|---|---|
| shell | 7.7 kg | 35% |
| engine | 5.2 kg | 24% |
| plumbing, avionics and fixed | 9.1 kg | 41% |

plumbing, avionics and fixed is 41% of stage structure. The engine is sized at thrust over g0 times a thrust-to-weight of 60, which is below every engine in the flown table (66 to 183, median 82), and it is the single largest term. The wall driver is **minimum gauge**, so stiffening it would add mass without adding capability -- stringers buy buckling resistance and a gauge-limited wall has none to buy. This matters because the obvious reading of a heavy coefficient is that the structure needs improving, and for this vehicle the structure is already as thin as the process allows.

## Mission verification

Flown apogee **396.6 km** against 400 km requested (**0.8%** error); downrange 38.2 km, max-Q 49.0 kPa, separations 57.2 s.

Peak axial acceleration **3.8 g** (stage 1 3.8 g, stage 2 3.5 g). This is what sizes the structure, and it is a property of the architecture rather than a choice: thrust is held while mass falls, so acceleration climbs through each burn.


## Nozzle

| quantity | value |
|---|---|
| throat / exit radius | 7.3 / 25.4 mm |
| area ratio | 12.0 |
| contour | 80% bell, 54 mm long, exiting at 9 deg |
| divergence efficiency | 0.9938 |
| wall / mass | 1.50 mm, 0.08 kg of Inconel |

The contour is a quadratic pinned by four constraints that are all given or forced -- throat radius, the exit radius the area ratio demands, and the flow angle at each end -- so nothing about it is read off a chart. Its shape now has a consequence: divergence loss multiplies thrust, and a 25 degree exit would cost 4.7% of specific impulse against this one's 0.6%. The wall is offset along the surface normal, so it is constant-thickness sheet rather than thinning where the contour is steep.

## Thermal

| quantity | value |
|---|---|
| throat diameter | 14.7 mm |
| throat heat flux | 46.3 MW/m^2 at a 800 K wall |
| adiabatic wall temperature | 3563 K |
| total heat into the walls | 136 kW, 3.29% of exhaust power |
| regenerative cooling | rp1 rises 421 K to 721 K (limit 700 K) |
| cooling closes | **NO**, margin -21 K |

Gas properties are the real equilibrium mixture's -- Prandtl 0.591, Reynolds 4.52e+05 -- not a textbook value for air. The convective correlation is the standard turbulent form; what makes it checkable is its scalings, and heat flux is asserted to go as throat diameter to the -0.200 and chamber pressure to the 0.8. The cooling check is an energy balance and involves no correlation at all.
| peak skin temperature | 594 K at 23.0 km |

> The skin reaches 594 K. That is inside the 1250 K service limit of rene-41 -- the repair loop selected that alloy for this reason, having started from aluminium, which stops being useful at 450 K. The margins below still use a room-temperature allowable, so they are optimistic by an amount the catalogue has no data to quantify. This is a radiation-equilibrium steady state and the vehicle passes through quickly, so it is an upper bound rather than what the structure actually reaches.

> The fuel flow cannot carry this heat load. The engine needs film cooling, an ablative liner, or a lower chamber pressure. Reported rather than ignored, because it is a harder constraint than any structural margin in the table below.
## Component verification

| component | load case | load | wall | driver | buckling margin | shell p95 | p99 | peak | 1st mode | mass | Izz | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nose cone | drag plus normal force at max-Q, 1.5 ultimate | 200 N | 0.80 mm | minimum gauge | 635.45x | 2.5 MPa | 4 | 8 MPa | 4666 Hz | 45 g | 1.72e-05 | PASS |
| thrust structure | engine thrust into the aft ring | 4000 N | 0.80 mm | minimum gauge | 31.77x | 50.3 MPa | 73 | 157 MPa | 8732 Hz | 27 g | 1.03e-05 | PASS |
| fin set | one fin's share of fin normal force at 5 deg, 1.5 ultimate | 200 N | 0.80 mm | minimum gauge | 635.45x | 15.3 MPa | 31* | 81 MPa | 1909 Hz | 76 g | 3.73e-05 | PASS |
| stage 1 tank | carries 60.5 kg propellant at 3.8 g | 4790 N | 0.80 mm | minimum gauge | 26.53x | 57.2 MPa | 68 | 165 MPa | 3290 Hz | 69 g | 2.66e-05 | PASS |
| interstage 1/2 | transmits lower-stage thrust to the stage above | 4790 N | 0.80 mm | minimum gauge | 26.53x | 61.6 MPa | 93 | 165 MPa | 6602 Hz | 33 g | 1.28e-05 | PASS |
| stage 2 tank | carries 21.3 kg propellant at 3.5 g | 1385 N | 0.80 mm | minimum gauge | 92.75x | 18.1 MPa | 22 | 51 MPa | 3688 Hz | 63 g | 2.06e-05 | PASS |

## Coupon stack (what was analysed)

The six analysed parts stacked nose-forward: 0.358 m in 6 sections, 313 g of structure, centre of gravity 0.174 m from the aft end, Ixx 3.552e-03 and Izz 1.356e-04 kg m^2.

These are **coupons, not the vehicle**. Body radius is clamped to 50 mm so the parts stay meshable, while this mission's reference diameter is 277 mm -- a factor of 6.9 in radius, so the coupons carry 313 g against the 36 kg of structure the planner sized. The stresses and modes above are about representative sections; the mass properties that describe the flight vehicle are below.

## Flight vehicle

| quantity | value |
|---|---|
| length | 1.61 m |
| diameter | 277 mm |
| wet mass | 127.5 kg |
| centre of gravity from aft end | 0.729 m (45% of length) |
| pitch/yaw inertia Ixx | 24.0 kg m^2 |
| roll inertia Izz | 1.2 kg m^2 |

## Flight loads on the assembly

| quantity | value |
|---|---|
| load case | max-Q 49.0 kPa at 5 deg incidence |
| aerodynamic side load | nose 0.5 kN + fins 1.1 kN |
| peak bending moment | 0.2 kN m at 0.70 m from aft (44% of length) |
| skin stress at that station | axial 3.5 + bending 3.9 = **7.4 MPa** on a 0.80 mm wall |
| that wall | sized here for the flight loads at 138 mm radius, driven by **minimum gauge** -- not carried over from the coupons, which are built at a clamped radius |
| margin against 578 MPa allowable | 77.93 |
| load set closes | shear 5.48e-13 N, moment 7.83e-03 N m -> **True** |

The load set is checked for closure rather than assumed to balance: a free vehicle must return shear and moment to zero at its aft end, and a distribution that does not still draws a smooth and entirely plausible moment curve.


## Skin buckling

| quantity | value |
|---|---|
| radius over thickness | 173 |
| classical critical stress | 770.7 MPa (a perfect cylinder; no real shell reaches it) |
| knockdown, compression / bending | 0.495 / 0.590 (NASA SP-8007) |
| allowable, compression / bending | 381.5 / 454.9 MPa |
| interaction R_c + R_b | 0.02 (must not exceed 1) |
| buckling margin | **56.18**, governed by compression |
| yield margin for comparison | 77.9 |

- Internal pressure is not credited. A pressurised tank buckles at a substantially higher stress than this, so the result is conservative for a tank and correct as written for an unpressurised interstage.


## Tank pressurisation

| stage | tank volume | ullage | helium | bottle | domes | total |
|---|---|---|---|---|---|---|
| 1 | 0.059 m3 | 316 kPa | 0.06 kg | 0.57 kg | 3.18 kg | **3.81 kg** |
| 2 | 0.021 m3 | 316 kPa | 0.02 kg | 0.20 kg | 2.69 kg | **2.91 kg** |

That is **6.7 kg** the mass budget above does not carry, 5.27% of gross and 67% of the payload it is competing with. The structural coefficient absorbs it only in the sense that a lumped number absorbs anything.

| membrane stress in the tank wall | value |
|---|---|
| hoop, p r / t | **82.0 MPa** tension |
| axial from the end domes, p r / 2t | 41.0 MPa tension |
| axial from flight loads | 3.5 MPa compression |
| bending at the peak station | 3.9 MPa |
| net axial | **+33.6 MPa** |
| von Mises, biaxial membrane | 71.4 MPa against 578 allowable |

- hoop is 11.1x the combined flight stress the wall was sized against: internal pressure, not flight loads, is the dominant membrane load on this tank

- the pressurised tank wall is in net axial tension, so it has no compressive buckling mode at this condition. That does not retire the buckling case, it scopes it: the relief lasts exactly as long as the pressure does. A tank is dry on the pad before pressurisation, dry in transport and handling, and dry once its stage is spent, and it must not fold in any of those. The interstages are dry throughout and carry the same axial load with no pressure to relieve them, which is why they are checked separately under 'interstage buckling, unpressurised' below

- tanks sized by volume: 0.038 m3 liquid oxygen + 0.022 m3 RP-1 at O/F 2.45

- helium is 0.06 kg in a 0.57 kg bottle, 1.04% of the propellant it pressurises

- tank ends are 3.18 kg across 4 domes at 0.80 mm, set by minimum gauge rather than by pressure -- the membrane requirement is only 0.057 mm

- net positive suction head of 20 m is ASSUMED from flown practice, not derived -- this project designs no pump

- liquid oxygen: acceleration supplies 9 kPa of the 224 kPa suction head

- The pressure terms above assume a closed tank with end domes, which is what a stage tank is. The shell model in the barrel section deliberately uses the open-ended reference p r / t with no axial term, because the thing it meshes is an open barrel. Both are right about their own subject and they are not the same subject: the axial relief below belongs to the tank, not to the barrel that was solved.


- pressure-fed tanks would need 143 bar and weigh 54 kg against 1 kg pump-fed, 44x -- the architecture is decided by the tank, not chosen


| stage | structural allowance | tankage needed | share | break-even dome gauge | affordable |
|---|---|---|---|---|---|
| 1 | 26.4 kg | 3.8 kg | **14%** | 6.49 mm | **True** |
| 2 | 9.3 kg | 2.9 kg | **31%** | 2.69 mm | **True** |

The verdict rests on a 0.80 mm minimum dome gauge, which is an assumption about welding and handling rather than a derived quantity -- the membrane requirement at this pressure is under a fifth of a millimetre. The break-even column is what that gauge would have to be for each stage to fit, so a reader can weigh the finding against the assumption instead of taking it on trust.


## Interstages: the structure with nothing in it

| section | length | load | stress | shell margin | column margin | Batdorf Z | governs |
|---|---|---|---|---|---|---|---|
| interstage 1/2 | 86 mm | 1.5 kN | 2.2 MPa | **80.72** | 1278059 | 63 | shell |

- interstage 1/2: carries 41 kg at 3.8 g, the peak of the stage below it

- interstage 1/2: Batdorf Z = 63, below 100: this shell is short enough that its end restraint raises the real buckling stress above the long-cylinder value used here. The shell margin is conservative by an amount this does not quantify

- interstage 1/2: bending at its own station (0.99 m from aft) is 3.0 MPa, read from the solved moment curve rather than taken as zero or as the peak

These margins are at the **sized** wall of 0.80 mm, not the 3.0 mm representative gauge the CAD is drawn at. That is the conservative choice by a wide margin: buckling margin goes as t squared, so the drawn geometry would read about 14x these numbers. The conclusion does not depend on which wall a reader believes, which is the only reason it is safe to have two.


The column mode is Euler's pi^2 E I / (kL)^2 with I = pi r^3 t, at pinned ends. It is here because the shell check takes no length and so cannot see a tube that bows as a whole rather than folding locally -- on these short interstages it is nowhere near governing, which is a result and not a reason to have skipped it.


## Bending modes of the assembly

| quantity | value |
|---|---|
| first elastic bending mode | **201.6 Hz** free-free |
| next modes | 531.4 Hz, 1019.0 Hz, 1681.8 Hz |
| rigid-body modes found | 2 (a free planar beam has exactly 2) -> **True** |
| section | 0.80 mm wall at 138 mm radius, E 218 GPa |

Control bandwidth has to sit well below 201.6 Hz -- the usual allowance is a factor of five to ten -- or the autopilot drives the structure instead of steering it. This packet does not size a control system, so that comparison is left open rather than claimed as satisfied.


## Propellant slosh

| tank | fill | slosh mode | participating mass | vs first bending |
|---|---|---|---|---|
| stage 1 | 90% | 3.86 Hz | 4 kg (7% of liquid) | ratio 0.019 |
| stage 1 | 50% | 3.86 Hz | 4 kg (13% of liquid) | ratio 0.019 |
| stage 1 | 20% | 3.84 Hz | 4 kg (32% of liquid) | ratio 0.019 |
| stage 2 | 90% | 3.86 Hz | 4 kg (20% of liquid) | ratio 0.019 |
| stage 2 | 50% | 3.82 Hz | 4 kg (36% of liquid) | ratio 0.019 |
| stage 2 | 20% | 3.29 Hz | 3 kg (66% of liquid) | ratio 0.016 |

Closest approach to the first bending mode is a ratio of 0.019 -- separated by more than an octave.

Structural coupling is not a concern at these frequencies. Control coupling may still be: the slosh modes here sit at a few hertz, which is where launch vehicle control bandwidth normally lives, and this packet does not size a control system. Baffles are sized below where the separation criterion requires them, but that criterion is about damping the mode, not about keeping it clear of a control loop nobody here has designed.


## Control authority

| quantity | value |
|---|---|
| condition | max-Q 49.0 kPa at 5 deg incidence |
| aerodynamic moment about the CG | 0.3 kN m |
| thrust x gimbal arm | 3.1 kN x 0.73 m |
| gimbal deflection required | **8.0 deg** |
| assumed available | 8.0 deg (typical production engine, not a hardware specification) |
| authority | **True** (utilisation 1.00) |

- The vehicle is statically stable, so this deflection is spent overcoming its own fins rather than correcting an instability. Larger fins buy static margin and cost control authority.

| frequency | value |
|---|---|
| rigid-body pitch (weathercock) at max-Q | 1.94 Hz |
| stage 1 slosh at max-Q | 3.86 Hz |
| ratio | **1.99** |
| first bending | 201.6 Hz |
| usable control band | No usable band: flying the vehicle needs at least 5.82 Hz while the slosh caps bandwidth at 0.77 Hz. The slosh lies inside the required band rather than above it, so added damping cannot open it: this needs a notch filter at that frequency, hardware that moves the mode, or an autopilot designed to fly through it. |
| lowest flexible mode / rigid-body mode | **1.99** |
| verdict robust to the separation rules | **True** |

The verdict holds across every rigid-body margin from 1.5 to 3 and every flexible separation from 1.5 to 5, so it is a property of the vehicle rather than of the factors chosen. The lowest flexible mode sits at 1.99 times the rigid-body mode; below about 3 there is no bandwidth that dominates one without exciting the other.


**The separation needs baffles.** At the bare-tank damping of 0.0005 the rule is 5.0x and this vehicle has 1.99x. 1 ring baffle(s) 16 mm wide raise damping to 0.044 -- a factor of 88 -- which takes the requirement to 1.9x, below what the vehicle already has, for 0.16 kg.


This verdict previously used a coincidence window, passing anything outside 0.8 to 1.25 while the criterion the damping actually implies sat unused in the module next to it.


**Baffles cannot close this.** the control bandwidth this vehicle needs (5.82 Hz) is above its slosh frequency (3.86 Hz), so the mode lies inside the control band rather than above it. Baffles add damping but do not move the frequency, so no baffle closes this. It needs a notch filter at the slosh frequency, a tank that sloshes elsewhere, or an autopilot designed to fly through the mode


| mode | frequency | vs crossover | stabilisation |
|---|---|---|---|
| slosh | 3.86 Hz | 0.66x | **phase** |
| first bending | 201.59 Hz | 34.63x | **gain** |

slosh sits below crossover and must be phase stabilised: the control design has to model it rather than filter it out. Standard practice, and not something this packet can verify, since it does not design a control system.


**Static margin was traded for control authority.** Fins sized purely for stability left the engine short of gimbal; the loop searched downward until it could steer.

| target margin | fin span | CNa | gimbal needed | ok |
|---|---|---|---|---|
| 1.50 cal | 391 mm | 14.64 /rad | 44.19 deg | no |
| 1.40 cal | 342 mm | 12.53 /rad | 33.85 deg | no |
| 1.30 cal | 304 mm | 10.96 /rad | 26.89 deg | no |
| 1.20 cal | 275 mm | 9.73 /rad | 21.77 deg | no |
| 1.10 cal | 251 mm | 8.76 /rad | 17.81 deg | no |
| 1.00 cal | 231 mm | 7.96 /rad | 14.63 deg | no |
| 0.90 cal | 214 mm | 7.29 /rad | 12.03 deg | no |
| 0.80 cal | 199 mm | 6.73 /rad | 9.84 deg | no |
| 0.70 cal | 186 mm | 6.25 /rad | 7.98 deg | yes |

Fins resized for 0.70 calibers of static margin, down from 1.50, so the engine can trim the vehicle at max-Q within 8.0 degrees.



## Stage separation

| separation | spent | upper | closing rate | coast to clear |
|---|---|---|---|---|
| 1/2 | 26.4 kg | 40.5 kg | 1.98 m/s | **0.21 s** |

Plume clearance is taken as 1.5 body diameters (0.42 m), because a vacuum plume spreads well beyond the nozzle that produced it. Tip-off and plume impingement on the spent stage are not modelled; this answers only whether the gap opens fast enough.


## Nozzle against its own ambient

| stage | expansion | sized at | ignites at | separation limit | attached |
|---|---|---|---|---|---|
| 1 | 12 | 101.33 kPa | 0.0 km, 101.33 kPa | 25.8 | **True** |
| 2 | 30 | 0.00 kPa | 24.7 km, 5.56 kPa | 259.9 | **True** |

| stage | thrust-to-weight asked | flown | error |
|---|---|---|---|
| 1 | 2.46 | 2.46 | +0.0% |
| 2 | 1.64 | 1.63 | -0.8% |

The separation limit is the same `separation_limited_ratio` the trajectory integrator uses, not a second copy of the criterion: a check that re-derives the physics it checks will agree with itself and drift from the model.


## Stability

| quantity | value |
|---|---|
| fin span (each of 4) | 186 mm |
| fin root / tip chord | 277 / 138 mm, sweep 166 mm |
| fin drag, absent from the flown trajectory | Cd 0.0188 on body frontal area, **5%** of the body's 0.378 |
| fin planform vs body frontal area | 2.6x |

The apogee under mission verification is a finless vehicle's. Adding this drag costs roughly 1% of apogee, about 23 kg of gross mass to recover -- small against the other uncertainties here, and always in the optimistic direction. Interference drag where the fins meet the body is not included. It is real and positive, so this is a floor on fin drag rather than an estimate of it. Skin friction uses a single representative coefficient of 0.003; the true value varies by about a factor of two across an ascent.

| centre of pressure | 0.536 m from aft |
| centre of gravity | 0.729 m from aft |
| static margin | 0.70 calibers (target 0.7, sized for liftoff) |
| normal force slope | nose 2.00 + fins 4.25 = 6.25 /rad |

| burn state | vehicle mass | centre of gravity | static margin |
|---|---|---|---|
| liftoff | 127.5 kg | 0.729 m | 0.70 cal |
| stage 1 burnout | 67.0 kg | 0.943 m | 1.47 cal |

Fins are sized by solving for the span that meets the margin, not assumed and then checked. The nose centre of pressure comes from slender-body theory as L - V/A_base, which needs only the nose volume and reproduces the exact families (cone 2L/3, von Karman L/2) to the last digit. The fin set is Barrowman, whose CN_alpha converges onto Jones' slender-wing result pi AR/2 as aspect ratio goes to zero and whose unswept-rectangular centre of pressure is exactly the quarter chord -- two limits with known answers, which is what makes its constants checkable rather than merely quoted.

## Assembly

The vehicle built as geometry: 1.99 m over 9 parts, 9 of them exported to STEP under `cad/`.

| part | kind | station | length | mass |
|---|---|---|---|---|
| nozzle | revolve | -0.054 m | 54 mm | 0.03 kg |
| stage 1 tank | shell | 0.000 m | 986 mm | 6.87 kg |
| fin 1 | extrude | 0.069 m | 277 mm | 0.39 kg |
| fin 2 | extrude | 0.069 m | 277 mm | 0.39 kg |
| fin 3 | extrude | 0.069 m | 277 mm | 0.39 kg |
| fin 4 | extrude | 0.069 m | 277 mm | 0.39 kg |
| interstage 1/2 | loft | 0.986 m | 86 mm | 0.55 kg |
| stage 2 tank | shell | 1.072 m | 409 mm | 2.62 kg |
| nose cone | revolve | 1.481 m | 509 mm | 2.35 kg |

### Does the mass budget hold the vehicle?

| term | mass |
|---|---|
| skin, as drawn | 14.0 kg |
| engine, from liftoff thrust at T/W 60 | 5.2 kg |
| pressurisation, helium and bottles | 6.7 kg |
| thermal protection and slosh baffles | 0.3 kg |
| accounted for | 26.2 kg |
| structural budget | 35.7 kg |
| slack | +9.5 kg |

> The budget holds, with 9.5 kg left for plumbing, avionics, tank domes and separation hardware -- none of which the geometry draws.

Stage lengths come from propellant volume at LOX/RP-1 bulk density and each stage is a uniform cylinder of its wet mass -- coarse, since a real stage has domes, a dry engine at one end and a moving liquid level, but built only from numbers the planner produced, and the wet mass reproduces the planner's gross of 127.5 kg. Pitch inertia is 20x roll, as it must be for a long thin vehicle.

Sizing is on p95. Across a 16x mesh refinement on one part the median moved 2.8%, p95 13.8%, p99 36.6% and the peak 268% -- p99 is not stable enough to design against at the mesh densities this loop can afford, because with ~1,200 nodes its top percent is a dozen nodes all on the same corner. A starred p99 marks a part whose p99 exceeds twice its p95: that is a stress concentration wanting a fillet or a doubler, not a wall that wants thickening. The peak column never converges and is shown only to locate it.

Wall thickness and buckling margin size the thin shell; the shell FEA column is CalculiX on that same hollow geometry, so the meshed part is the part being designed rather than a solid billet with the same outer dimensions. The 1st mode column is a CalculiX *FREQUENCY solve on that same mesh, clamped at the aft face: it is what a static check cannot see, and it is the quantity a flutter or coupled-loads assessment starts from. Mass and Izz are computed on that same solid, exact for the geometry, in kg and kg m^2 about the centroid.

## What the design loop changed

| step | change | gross |
|---|---|---|
| 3 | nose shape chosen | 127.5 kg |
| knobs | chamber pressure, bar moved from 55 to 110 to satisfy a constraint | -- |
| knobs | thrust-to-weight by stage moved from [4.50, 3.00, 2.20, 2.00] to [2.46, 1.64, 1.20, 1.20] to satisfy a constraint | -- |

Every row is a change the loop made to satisfy a constraint it could not otherwise meet. A design that reaches a clean verdict after four repairs is a different claim from one that was right at the first evaluation, and nothing else in this packet distinguishes them.


## Are these margins bigger than their own error bars?

| check | margin | outside measured uncertainty |
|---|---|---|
| tank wall under pressure | 8.092 | **True** |
| skin buckling | 56.180 | **True** |
| interstage buckling, unpressurised | 80.720 | **True** |

Every passing margin clears its allowable by more than the 14.5% this project has measured between element orders, so no verdict here rests on numerical noise.


## Flight barrel, at flight scale

| quantity | value |
|---|---|
| mesh | 768 shell elements, 800 nodes |
| membrane stress | 3.55 MPa |
| closed form | 3.53 MPa (+0.63%) |
| peak, at the clamped end | 3.70 MPa |

This is the flight barrel, not a coupon. The component table above analyses parts at 20 mm radius because a 0.80 mm wall cannot be resolved with solid elements at 138 mm -- it would take on the order of a billion tetrahedra. Shell elements carry the thickness as a property, so the same barrel is a few hundred elements.

- Compared on the middle 90% of nodes: the clamped base introduces a bending boundary layer the membrane solution does not model, and it perturbs the stress in opposite directions under axial load and under pressure.

| stage | length | wall | driver | axial load | stress | vs closed form |
|---|---|---|---|---|---|---|
| 1 | 0.99 m | 0.80 mm | minimum gauge | 2 kN | 2.2 MPa | +0.65% |
| 2 | 0.35 m | 0.80 mm | minimum gauge | 0 kN | 0.5 MPa | +0.49% |

Each barrel is sized for the mass it supports at peak axial acceleration, at the flight radius -- not carried over from the coupons, whose walls were sized at 20 mm and mean nothing here. Stage 1 is worst at 2.2 MPa against a 578 MPa allowable.



## Packet self-consistency

22 of 22 internal cross-checks agree, comparing numbers the packet already reports against each other: gross mass against the stack it lists; one structural coefficient across every stage; each component's mass over its volume against the density of the alloy the design selected; the inputs each subsystem used against the ones the caller asked for; the stage count against the split it was built from; the apogee error against the apogee it is computed from; the normal force slope, centre of pressure and static margin against the stations they are measured between; every in-line part meeting its neighbour without overlap or gap. Six defects in this packet were of exactly that shape and every one was invisible to the tests, because each individual model was right and only the connection between them was wrong.


## Assembly verification

| check | result | detail |
|---|---|---|
| skin buckling | **PASS** | interaction 0.02, margin 56.18 governed by compression |
| tank wall under pressure | **PASS** | hoop 82 MPa, von Mises 71 MPa against 578 allowable; net axial +34 MPa so the wall is in tension; 6.7 kg of helium and bottles charged to the mass closure below |
| each stage can afford its own tankage | **PASS** | worst stage uses 31% of its structural allowance for tankage |
| interstage buckling, unpressurised | **PASS** | 1 dry section(s), worst margin 80.72 governed by the shell mode |
| slosh / pitch-mode separation | **PASS** | slosh 3.86 Hz against pitch 1.94 Hz, ratio 1.99 against 5.0 required at a bare-tank damping of 0.0005; 1 ring baffle(s) 16 mm wide raise damping to 0.044, which drops the requirement to 1.9 and costs 0.16 kg |
| flexible mode stabilisation | **REQUIRED** | slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 11 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it |
| thrust vector control authority | **PASS** | 8.0 deg required against 8.0 available |
| stage separation clearance | **PASS** | 1 separation(s), longest coast to plume clearance 0.21 s |
| nozzle sized for its ignition ambient | **PASS** | 2 nozzle(s) attached at ignition, each throat sized at the pressure its stage lights in |
| mass budget holds the vehicle | **PASS** | skin as drawn 14.0 kg + engine 5.2 kg + pressurisation 6.7 kg = 26.2 kg against a 35.7 kg budget, slack +9.5 kg |
| flight barrel stress | **PASS** | 768 shell elements at 138 mm radius: 3.6 MPa against a 578 MPa allowable, +0.6% from closed form; worst of 2 per-stage barrels 2.2 MPa |
| skin survives its own peak temperature | **PASS** | rene-41 is rated to 1250 K and the skin reaches 594 K |
| throat survives its own heat flux | **PASS** | the throat sees 46.3 MW/m^2 against the 90 MW/m^2 a well-cooled copper throat takes |
| regenerative cooling closes | **FAIL** | rp1 leaves the jacket at 721 K against its own 700 K limit, 21 K past it. The coolant cannot carry the heat load: this is a burn-through, not a thin margin |
| payload survives peak axial acceleration | **PASS** | the payload sees 3.8 g, within the 10 g a payload is generically qualified to, so any conventionally rated payload survives the ride |

1 check(s) marked REQUIRED are neither passed nor failed: they name real work this packet cannot do. Claiming they pass would report checks that never ran; claiming they fail would suggest defects where there are none.

- **flexible mode stabilisation** -- slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 11 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it.


1 assembly-level check(s) failed while every component passed its own coupon test. The components are not wrong -- each one survives the load it was given. What fails is the vehicle they add up to, and no per-part analysis can see it.


Allowable 578 MPa, derived from rene-41 at 850 MPa (typical (non-statistical)) with a yield factor of safety of 1.25 and a 0.85 knockdown. All 6 coupons passed: **True**. Assembly checks failed: **1**. Requirements unverified: **1**.

Overall: **FAILED**


This allowable is not certifiable and the packet should not be read as though it were. The catalogue carries typical strengths rather than A- or B-basis values, so the knockdown above stands in for a statistical basis that does not exist here:

- Catalogue strength is a typical value, not an A- or B-basis allowable. A knockdown stands in for the statistical basis and is a judgement, not a tolerance bound.
- Allowable is a room-temperature value applied at 594 K. No yield-versus-temperature data is available for this material, so the real hot allowable is lower by an unquantified amount.

Discretisation error is measured separately and is not included in any margin quoted here. Against an exact Lame solution (`artifacts/verification/fea_mesh_convergence.json`) the C3D4 linear tetrahedra this pipeline writes converge first-order in stress (p = 1.31) and read 9.8% low on surface stress at 34,493 elements, against a 40,000 element budget; quadratic C3D10 elements reach a lower field error with 661.

On the real corpus parts that number is larger and two-sided. Solving twelve components at identical meshes and loads under both element types (`artifacts/verification/element_order_ab.json`) moved the p95 this loop sizes against by a median of 1.1% but a range of -13.9% to +14.5%. The small median belongs to smooth parts like body tubes; the double-digit ends belong to fins and nose cones, where the field is dominated by stress concentrations. Read the component margins below as carrying at least that much numerical uncertainty.
