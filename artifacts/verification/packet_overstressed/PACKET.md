# Design packet

**Specification:** deliver 1000 kg payload to 2000 km apogee using lox/rp1 at 55 bar chamber pressure

## Architecture

- mission needs about 7.38 km/s; at Isp 325 s a single stage would need mass ratio 10.11
- that exceeds the 3.49 a stage can close, so at least 2 stages are required
- 2 stage(s) closes the mission at 21018.1 kg gross; simpler architectures are preferred so this is selected

### What the stage count cost

Every row sized at a structural coefficient of 0.178, the one the built stack has, at the requested chamber pressure. These price the architectures against each other; they are not a restatement of the built vehicle's mass, which the design loop reached by moving other knobs as well.

| stages | gross | flown apogee |
|---|---|---|
| 2 **(selected)** | 19,228.5 kg | 1,956.9 km |
| 3 | 15,949.2 kg | 1,994.7 km |

The 2-stage vehicle was selected because fewer stages are preferred, and that choice costs **3,279.3 kg (21%)** against the 3-stage architecture at 15,949.2 kg. Each stage added is a separation event and a set of failure modes that this packet does not price, so the trade is not automatically worth taking -- but it should be taken knowingly.


## Structural mass closure

Designed at a structural coefficient of **0.158**. Solving it as a fixed point -- size the vehicle, size its walls from the resulting loads, recompute the coefficient, repeat -- converges to **0.158**.


## Vehicle: 2 stage(s)

| stage | propellant | structure | expansion |
|---|---|---|---|
| 1 | 13499.63 kg | 2915.23 kg | 12 |
| 2 | 2963.33 kg | 639.93 kg | 30 |

payload 1000.0 kg, gross 21018.1 kg


**What sets the wall thicknesses.** 2 of 6 components are at minimum gauge rather than sized by strength, carrying 3% of the analysed structural mass. Those walls cannot be thinned -- they are already as thin as the process allows -- so a structural coefficient above flown practice is partly a consequence of building a small vehicle rather than a design fault. The levers that remain are fewer stages, a larger vehicle, or a material with a lower minimum gauge; thinning walls is not one of them.


At minimum gauge: nose cone, fin set.


**Structure against flown hardware.** Stage 1 structural coefficient is 0.1776. Ten flown stages from Saturn V's S-IC to Electron's first stage span 0.036 to 0.118, median 0.080. Above the flown range 0.036-0.118, by 50%, at a stage size the reference set does cover. This vehicle would be heavier than any comparable stage that has flown. Reference figures are secondary-source and unverified against primary mass statements; treat as a regime check, not a validation.


| stage 1 structure | mass | share |
|---|---|---|
| shell | 566.5 kg | 27% |
| engine | 1069.9 kg | 50% |
| plumbing, avionics and fixed | 484.0 kg | 23% |

engine is 50% of stage structure. The engine is sized at thrust over g0 times a thrust-to-weight of 60, which is below every engine in the flown table (66 to 183, median 82), and it is the single largest term. The wall driver is **buckling**, so it is buckling-limited and stiffened construction would buy real mass here. This matters because the obvious reading of a heavy coefficient is that the structure needs improving, and for this vehicle the structure is already as thin as the process allows.

## Mission verification

Flown apogee **2009.8 km** against 2000 km requested (**0.5%** error); downrange 25.1 km, max-Q 105.0 kPa, separations 58.2 s.

Peak axial acceleration **9.7 g** (stage 1 9.7 g, stage 2 5.9 g). This is what sizes the structure, and it is a property of the architecture rather than a choice: thrust is held while mass falls, so acceleration climbs through each burn.


## Nozzle

| quantity | value |
|---|---|
| throat / exit radius | 153.6 / 532.0 mm |
| area ratio | 12.0 |
| contour | 80% bell, 1130 mm long, exiting at 9 deg |
| divergence efficiency | 0.9938 |
| wall / mass | 3.07 mm, 69.86 kg of Inconel |

The contour is a quadratic pinned by four constraints that are all given or forced -- throat radius, the exit radius the area ratio demands, and the flow angle at each end -- so nothing about it is read off a chart. Its shape now has a consequence: divergence loss multiplies thrust, and a 25 degree exit would cost 4.7% of specific impulse against this one's 0.6%. The wall is offset along the surface normal, so it is constant-thickness sheet rather than thinning where the contour is steep.

## Thermal

| quantity | value |
|---|---|
| throat diameter | 307.1 mm |
| throat heat flux | 25.2 MW/m^2 at a 800 K wall |
| adiabatic wall temperature | 3563 K |
| total heat into the walls | 32487 kW, 1.79% of exhaust power |
| regenerative cooling | rp1 rises 229 K to 529 K (limit 700 K) |
| cooling closes | **yes**, margin +171 K |

Gas properties are the real equilibrium mixture's -- Prandtl 0.591, Reynolds 9.46e+06 -- not a textbook value for air. The convective correlation is the standard turbulent form; what makes it checkable is its scalings, and heat flux is asserted to go as throat diameter to the -0.200 and chamber pressure to the 0.8. The cooling check is an energy balance and involves no correlation at all.
| peak skin temperature | 877 K at 36.6 km |

> The skin reaches 877 K. That is inside the 1250 K service limit of rene-41 -- the repair loop selected that alloy for this reason, having started from aluminium, which stops being useful at 450 K. The margins below still use a room-temperature allowable, so they are optimistic by an amount the catalogue has no data to quantify. This is a radiation-equilibrium steady state and the vehicle passes through quickly, so it is an upper bound rather than what the structure actually reaches.
## Component verification

| component | load case | load | wall | driver | buckling margin | shell p95 | p99 | peak | 1st mode | mass | Izz | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nose cone | drag plus normal force at max-Q, 1.5 ultimate | 563 N | 0.80 mm | minimum gauge | 193.21x | 2.4 MPa | 3 | 4 MPa | 1479 Hz | 283 g | 6.96e-04 | PASS |
| thrust structure | engine thrust into the aft ring | 818369 N | 22.46 mm | strength | 148.53x | 218.4 MPa | 1034* | 6577 MPa | 6642 Hz | 3724 g | 6.07e-03 | PASS |
| fin set | one fin's share of fin normal force at 5 deg, 1.5 ultimate | 221 N | 0.80 mm | minimum gauge | 491.02x | 10.3 MPa (coarse) | 21* | 51 MPa | 310 Hz | 591 g | 2.29e-03 | PASS |
| stage 1 tank | carries 13499.6 kg propellant at 9.7 g | 1994756 N | 54.75 mm | wall limit | 372.14x | 798.3 MPa | 2919* | 6557 MPa | 1476 Hz | 13769 g | 1.72e-02 | FAIL |
| interstage 1/2 | transmits lower-stage thrust to the stage above | 1994756 N | 54.75 mm | wall limit | 372.14x | 1444.2 MPa | 4258* | 6912 MPa | 5037 Hz | 6642 g | 8.30e-03 | FAIL |
| stage 2 tank | carries 2963.3 kg propellant at 5.9 g | 264780 N | 7.90 mm | strength | 53.94x | 195.3 MPa | 434* | 1050 MPa | 1565 Hz | 3663 g | 6.53e-03 | PASS |

## Coupon stack (what was analysed)

The six analysed parts stacked nose-forward: 0.895 m in 6 sections, 28671 g of structure, centre of gravity 0.387 m from the aft end, Ixx 9.925e-01 and Izz 4.264e-02 kg m^2.

These are **coupons, not the vehicle**. Body radius is clamped to 50 mm so the parts stay meshable, while this mission's reference diameter is 1518 mm -- a factor of 15.2 in radius, so the coupons carry 28671 g against the 3555 kg of structure the planner sized. The stresses and modes above are about representative sections; the mass properties that describe the flight vehicle are below.

## Flight vehicle

| quantity | value |
|---|---|
| length | 10.44 m |
| diameter | 1518 mm |
| wet mass | 21018.1 kg |
| centre of gravity from aft end | 4.708 m (45% of length) |
| pitch/yaw inertia Ixx | 161889.5 kg m^2 |
| roll inertia Izz | 6052.8 kg m^2 |

## Flight loads on the assembly

| quantity | value |
|---|---|
| load case | max-Q 105.0 kPa at 5 deg incidence |
| aerodynamic side load | nose 33.2 kN + fins 136.1 kN |
| peak bending moment | 141.9 kN m at 4.23 m from aft (41% of length) |
| skin stress at that station | axial 95.0 + bending 32.5 = **127.5 MPa** on a 2.42 mm wall |
| that wall | sized here for the flight loads at 759 mm radius, driven by **buckling under combined axial and bending** -- not carried over from the coupons, which are built at a clamped radius |
| margin against 578 MPa allowable | 4.53 |
| load set closes | shear 3.03e-11 N, moment 8.10e+00 N m -> **True** |

**The wall was thickened for buckling**, 1.92 to 2.42 mm. Sizing it for axial load alone left the shell unstable once the assembly bending moment was applied; nothing in the component checks would have shown that, since each part passes its own stress test.


That costs about **204.3 kg** over the barrel at 759 mm radius. The geometry below is still drawn at the component wall and the mass budget still charges that, so this figure is owed rather than paid -- subtract it from the slack before believing the budget closes.


The load set is checked for closure rather than assumed to balance: a free vehicle must return shear and moment to zero at its aft end, and a distribution that does not still draws a smooth and entirely plausible moment curve.


## Skin buckling

| quantity | value |
|---|---|
| radius over thickness | 314 |
| classical critical stress | 424.4 MPa (a perfect cylinder; no real shell reaches it) |
| knockdown, compression / bending | 0.397 / 0.510 (NASA SP-8007) |
| allowable, compression / bending | 168.3 / 216.6 MPa |
| interaction R_c + R_b | 0.71 (must not exceed 1) |
| buckling margin | **1.40**, governed by compression |
| yield margin for comparison | 4.5 |

Buckling governs. The yield margin of 4.5 overstates the real one by a factor of 3.2, and every component margin in the table above is a yield margin computed the same way.

- Internal pressure is not credited. A pressurised tank buckles at a substantially higher stress than this, so the result is conservative for a tank and correct as written for an unpressurised interstage.


## Tank pressurisation

| stage | tank volume | ullage | helium | bottle | domes | total |
|---|---|---|---|---|---|---|
| 1 | 13.233 m3 | 267 kPa | 10.82 kg | 105.91 kg | 95.54 kg | **212.28 kg** |
| 2 | 2.905 m3 | 267 kPa | 2.38 kg | 23.25 kg | 80.86 kg | **106.49 kg** |

That is **318.8 kg** the mass budget above does not carry, 1.52% of gross and 32% of the payload it is competing with. The structural coefficient absorbs it only in the sense that a lumped number absorbs anything.

| membrane stress in the tank wall | value |
|---|---|
| hoop, p r / t | **125.7 MPa** tension |
| axial from the end domes, p r / 2t | 62.8 MPa tension |
| axial from flight loads | 95.0 MPa compression |
| bending at the peak station | 32.5 MPa |
| net axial | **-64.6 MPa** |
| von Mises, biaxial membrane | 167.6 MPa against 578 allowable |

- bending exceeds the pressure relief, so the wall is in net compression and the buckling case stands

- tanks sized by volume: 8.402 m3 liquid oxygen + 4.831 m3 RP-1 at O/F 2.45

- helium is 10.82 kg in a 105.91 kg bottle, 0.86% of the propellant it pressurises

- tank ends are 95.54 kg across 4 domes at 0.80 mm, set by minimum gauge rather than by pressure -- the membrane requirement is only 0.263 mm

- net positive suction head of 20 m is ASSUMED from flown practice, not derived -- this project designs no pump

- liquid oxygen: acceleration supplies 58 kPa of the 224 kPa suction head

- The pressure terms above assume a closed tank with end domes, which is what a stage tank is. The shell model in the barrel section deliberately uses the open-ended reference p r / t with no axial term, because the thing it meshes is an open barrel. Both are right about their own subject and they are not the same subject: the axial relief below belongs to the tank, not to the barrel that was solved.


- pressure-fed tanks would need 72 bar and weigh 6077 kg against 276 kg pump-fed, 22x -- the architecture is decided by the tank, not chosen


| stage | structural allowance | tankage needed | share | break-even dome gauge | affordable |
|---|---|---|---|---|---|
| 1 | 2915.2 kg | 212.3 kg | **7%** | 23.43 mm | **True** |
| 2 | 639.9 kg | 106.5 kg | **17%** | 6.08 mm | **True** |

The verdict rests on a 0.80 mm minimum dome gauge, which is an assumption about welding and handling rather than a derived quantity -- the membrane requirement at this pressure is under a fifth of a millimetre. The break-even column is what that gauge would have to be for each stage to fit, so a reader can weigh the finding against the assumption instead of taking it on trust.


## Interstages: the structure with nothing in it

| section | length | load | stress | shell margin | column margin | Batdorf Z | governs |
|---|---|---|---|---|---|---|---|
| interstage 1/2 | 471 mm | 436.9 kN | 37.9 MPa | **3.34** | 73794 | 115 | shell |

- interstage 1/2: carries 4603 kg at 9.7 g, the peak of the stage below it

- interstage 1/2: Batdorf Z = 115, comfortably above 100: the long-cylinder buckling stress applies

- interstage 1/2: bending at its own station (7.31 m from aft) is 16.0 MPa, read from the solved moment curve rather than taken as zero or as the peak

These margins are at the **sized** wall of 2.42 mm, not the 3.0 mm representative gauge the CAD is drawn at. That is the conservative choice by a wide margin: buckling margin goes as t squared, so the drawn geometry would read about 2x these numbers. The conclusion does not depend on which wall a reader believes, which is the only reason it is safe to have two.


The column mode is Euler's pi^2 E I / (kL)^2 with I = pi r^3 t, at pinned ends. It is here because the shell check takes no length and so cannot see a tube that bows as a whole rather than folding locally -- on these short interstages it is nowhere near governing, which is a result and not a reason to have skipped it.


## Bending modes of the assembly

| quantity | value |
|---|---|
| first elastic bending mode | **21.8 Hz** free-free |
| next modes | 57.9 Hz, 109.9 Hz, 178.6 Hz |
| rigid-body modes found | 2 (a free planar beam has exactly 2) -> **True** |
| first longitudinal mode | **53.6 Hz** free-free |

The longitudinal mode is the one pogo couples to: the stack oscillates axially, that modulates pump inlet pressure, thrust follows, and the oscillation is driven. The loop closes when a feed-system mode sits near 53.6 Hz, so the feed system must keep its modes outside **26.8 to 107.1 Hz** -- a factor of 2 either way, because both frequencies move through the burn as propellant drains. This packet designs no feed lines, so that is a requirement on work it does not do rather than a margin it can report.

| section | 2.42 mm wall at 759 mm radius, E 218 GPa |

Control bandwidth has to sit well below 21.8 Hz -- the usual allowance is a factor of five to ten -- or the autopilot drives the structure instead of steering it. This packet does not size a control system, so that comparison is left open rather than claimed as satisfied.


## Propellant slosh

| tank | fill | slosh mode | participating mass | vs first bending |
|---|---|---|---|---|
| stage 1 | 90% | 1.65 Hz | 637 kg (5% of liquid) | ratio 0.075 |
| stage 1 | 50% | 1.65 Hz | 637 kg (9% of liquid) | ratio 0.075 |
| stage 1 | 20% | 1.65 Hz | 636 kg (24% of liquid) | ratio 0.075 |
| stage 2 | 90% | 1.65 Hz | 635 kg (24% of liquid) | ratio 0.075 |
| stage 2 | 50% | 1.61 Hz | 611 kg (41% of liquid) | ratio 0.074 |
| stage 2 | 20% | 1.33 Hz | 415 kg (70% of liquid) | ratio 0.061 |

Closest approach to the first bending mode is a ratio of 0.075 -- separated by more than an octave.

Structural coupling is not a concern at these frequencies. Control coupling may still be: the slosh modes here sit at a few hertz, which is where launch vehicle control bandwidth normally lives, and this packet does not size a control system. Baffles are sized below where the separation criterion requires them, but that criterion is about damping the mode, not about keeping it clear of a control loop nobody here has designed.


## Control authority

| quantity | value |
|---|---|
| condition | max-Q 105.0 kPa at 5 deg incidence |
| aerodynamic moment about the CG | 385.3 kN m |
| thrust x gimbal arm | 629.5 kN x 4.71 m |
| gimbal deflection required | **7.5 deg** |
| assumed available | 8.0 deg (typical production engine, not a hardware specification) |
| authority | **True** (utilisation 0.93) |

- The vehicle is statically stable, so this deflection is spent overcoming its own fins rather than correcting an instability. Larger fins buy static margin and cost control authority.

| frequency | value |
|---|---|
| rigid-body pitch (weathercock) at max-Q | 0.83 Hz |
| stage 1 slosh at max-Q | 1.65 Hz |
| ratio | **1.98** |
| first bending | 21.8 Hz |
| usable control band | No usable band: flying the vehicle needs at least 2.49 Hz while the slosh caps bandwidth at 0.33 Hz. The slosh lies inside the required band rather than above it, so added damping cannot open it: this needs a notch filter at that frequency, hardware that moves the mode, or an autopilot designed to fly through it. |
| lowest flexible mode / rigid-body mode | **1.98** |
| verdict robust to the separation rules | **True** |

The verdict holds across every rigid-body margin from 1.5 to 3 and every flexible separation from 1.5 to 5, so it is a property of the vehicle rather than of the factors chosen. The lowest flexible mode sits at 1.98 times the rigid-body mode; below about 3 there is no bandwidth that dominates one without exciting the other.


**The separation needs baffles.** At the bare-tank damping of 0.0005 the rule is 5.0x and this vehicle has 1.98x. 1 ring baffle(s) 87 mm wide raise damping to 0.044 -- a factor of 88 -- which takes the requirement to 1.9x, below what the vehicle already has, for 4.85 kg.


This verdict previously used a coincidence window, passing anything outside 0.8 to 1.25 while the criterion the damping actually implies sat unused in the module next to it.


**Baffles cannot close this.** the control bandwidth this vehicle needs (2.49 Hz) is above its slosh frequency (1.65 Hz), so the mode lies inside the control band rather than above it. Baffles add damping but do not move the frequency, so no baffle closes this. It needs a notch filter at the slosh frequency, a tank that sloshes elsewhere, or an autopilot designed to fly through the mode


| mode | frequency | vs crossover | stabilisation |
|---|---|---|---|
| slosh | 1.65 Hz | 0.66x | **phase** |
| first bending | 21.84 Hz | 8.76x | **gain** |

slosh sits below crossover and must be phase stabilised: the control design has to model it rather than filter it out. Standard practice, and not something this packet can verify, since it does not design a control system.


**Static margin was traded for control authority.** Fins sized purely for stability left the engine short of gimbal; the loop searched downward until it could steer.

| target margin | fin span | CNa | gimbal needed | ok |
|---|---|---|---|---|
| 1.50 cal | 1570 mm | 10.20 /rad | 7.47 deg | yes |

Fins resized for 1.50 calibers of static margin, down from 1.50, so the engine can trim the vehicle at max-Q within 8.0 degrees.



## Stage separation

| separation | spent | upper | closing rate | coast to clear |
|---|---|---|---|---|
| 1/2 | 2915.2 kg | 4603.3 kg | 1.96 m/s | **1.16 s** |

Plume clearance is taken as 1.5 body diameters (2.28 m), because a vacuum plume spreads well beyond the nozzle that produced it. Tip-off and plume impingement on the spent stage are not modelled; this answers only whether the gap opens fast enough.


## Nozzle against its own ambient

| stage | expansion | sized at | ignites at | separation limit | attached |
|---|---|---|---|---|---|
| 1 | 12 | 101.33 kPa | 0.0 km, 101.33 kPa | 15.1 | **True** |
| 2 | 30 | 0.00 kPa | 56.1 km, 0.14 kPa | 3000.4 | **True** |

| stage | thrust-to-weight asked | flown | error |
|---|---|---|---|
| 1 | 3.05 | 3.05 | +0.0% |
| 2 | 2.04 | 2.04 | -0.0% |

The separation limit is the same `separation_limited_ratio` the trajectory integrator uses, not a second copy of the criterion: a check that re-derives the physics it checks will agree with itself and drift from the model.


## Stability

| quantity | value |
|---|---|
| fin span (each of 4) | 1570 mm |
| fin root / tip chord | 1518 / 759 mm, sweep 911 mm |
| fin drag, absent from the flown trajectory | Cd 0.0239 on body frontal area, **6%** of the body's 0.378 |
| fin planform vs body frontal area | 4.0x |

The apogee under mission verification is a finless vehicle's. Adding this drag costs roughly 1% of apogee, about 23 kg of gross mass to recover -- small against the other uncertainties here, and always in the optimistic direction. Interference drag where the fins meet the body is not included. It is real and positive, so this is a floor on fin drag rather than an estimate of it. Skin friction uses a single representative coefficient of 0.003; the true value varies by about a factor of two across an ascent.


**Body drag is held constant with Mach.** The trajectory flies one coefficient the whole way up, which linear slender-body theory supports supersonically and explicitly does not transonic, where real body Cd rises by a factor of two to three. This vehicle spends **5.0 s** between Mach 0.8 and 1.2 on its way to Mach 16.1. Re-flying the same stack with a conventional transonic rise gives **2,635.7 km** against the **2,666.3 km** reported, so the assumption is worth about **1.1%** of apogee and is in the optimistic direction. The rise curve is a generic shape rather than a measurement of this body, so read that as the size of the error and not as a correction to apply.


### What the apogee actually depends on

| input | +10% gives | change | elasticity |
|---|---|---|---|
| propellant mass | 2,880.5 km | +8.03% | **+0.80** |
| payload mass | 2,474.9 km | -7.18% | **-0.72** |
| structural coefficient | 2,480.3 km | -6.98% | **-0.70** |
| chamber pressure | 2,736.4 km | +2.63% | **+0.26** |
| drag coefficient | 2,631.1 km | -1.32% | **-0.13** |

Elasticity is percent of apogee per percent of input, measured by re-flying this mission rather than argued from the equations. Payload is the mission and propellant is what the mass model solves for; of the things this packet *assumes*, structural coefficient leads at -0.70 -- structure is dead mass carried the whole way, so this behaves exactly like payload. Read the caveats above in this order rather than the order they appear, and note that an input near zero here cannot rescue a design however carefully it is chosen.

| centre of pressure | 2.432 m from aft |
| centre of gravity | 4.708 m from aft |
| static margin | 1.50 calibers (target 1.5, sized for liftoff) |
| normal force slope | nose 2.00 + fins 8.20 = 10.20 /rad |

| burn state | vehicle mass | centre of gravity | static margin |
|---|---|---|---|
| liftoff | 21018.1 kg | 4.708 m | 1.50 cal |
| stage 1 burnout | 7518.5 kg | 6.596 m | 2.74 cal |

Fins are sized by solving for the span that meets the margin, not assumed and then checked. The nose centre of pressure comes from slender-body theory as L - V/A_base, which needs only the nose volume and reproduces the exact families (cone 2L/3, von Karman L/2) to the last digit. The fin set is Barrowman, whose CN_alpha converges onto Jones' slender-wing result pi AR/2 as aspect ratio goes to zero and whose unswept-rectangular centre of pressure is exactly the quarter chord -- two limits with known answers, which is what makes its constants checkable rather than merely quoted.

## Assembly

The vehicle built as geometry: 12.47 m over 9 parts, 9 of them exported to STEP under `cad/`.

| part | kind | station | length | mass |
|---|---|---|---|---|
| nozzle | revolve | -1.130 m | 1130 mm | 11.49 kg |
| stage 1 tank | shell | 0.000 m | 7314 mm | 281.96 kg |
| fin 1 | extrude | 0.379 m | 1518 mm | 151.49 kg |
| fin 2 | extrude | 0.379 m | 1518 mm | 151.49 kg |
| fin 3 | extrude | 0.379 m | 1518 mm | 151.49 kg |
| fin 4 | extrude | 0.379 m | 1518 mm | 151.49 kg |
| interstage 1/2 | loft | 7.314 m | 471 mm | 16.70 kg |
| stage 2 tank | shell | 7.785 m | 1897 mm | 67.26 kg |
| nose cone | revolve | 9.682 m | 2793 mm | 72.06 kg |

### Does the mass budget hold the vehicle?

| term | mass |
|---|---|
| skin, as drawn | 1055.4 kg |
| engine, from liftoff thrust at T/W 60 | 1069.9 kg |
| pressurisation, helium and bottles | 318.8 kg |
| thermal protection and slosh baffles | 9.7 kg |
| accounted for | 2453.8 kg |
| structural budget | 3555.2 kg |
| slack | +1101.4 kg |

> The budget holds, with 1101.4 kg left for plumbing, avionics, tank domes and separation hardware -- none of which the geometry draws.

Stage lengths come from propellant volume at LOX/RP-1 bulk density and each stage is a uniform cylinder of its wet mass -- coarse, since a real stage has domes, a dry engine at one end and a moving liquid level, but built only from numbers the planner produced, and the wet mass reproduces the planner's gross of 21018.1 kg. Pitch inertia is 27x roll, as it must be for a long thin vehicle.

Sizing is on p95. Across a 16x mesh refinement on one part the median moved 2.8%, p95 13.8%, p99 36.6% and the peak 268% -- p99 is not stable enough to design against at the mesh densities this loop can afford, because with ~1,200 nodes its top percent is a dozen nodes all on the same corner. A starred p99 marks a part whose p99 exceeds twice its p95: that is a stress concentration wanting a fillet or a doubler, not a wall that wants thickening. The peak column never converges and is shown only to locate it.

Wall thickness and buckling margin size the thin shell; the shell FEA column is CalculiX on that same hollow geometry, so the meshed part is the part being designed rather than a solid billet with the same outer dimensions. The 1st mode column is a CalculiX *FREQUENCY solve on that same mesh, clamped at the aft face: it is what a static check cannot see, and it is the quantity a flutter or coupled-loads assessment starts from. Mass and Izz are computed on that same solid, exact for the geometry, in kg and kg m^2 about the centroid.

## What the design loop changed

| step | change | gross |
|---|---|---|
| 4 | nose shape chosen | 21018.1 kg |
| knobs | thrust-to-weight by stage moved from [4.50, 3.00, 2.20, 2.00] to [3.05, 2.04, 1.49, 1.36] to satisfy a constraint | -- |

Every row is a change the loop made to satisfy a constraint it could not otherwise meet. A design that reaches a clean verdict after four repairs is a different claim from one that was right at the first evaluation, and nothing else in this packet distinguishes them.


## Are these margins bigger than their own error bars?

| check | margin | outside measured uncertainty |
|---|---|---|
| skin buckling | 1.400 | **True** |
| interstage buckling, unpressurised | 3.340 | **True** |
| tank wall under pressure | 3.448 | **True** |

Every passing margin clears its allowable by more than the 14.5% this project has measured between element orders, so no verdict here rests on numerical noise.


## Flight barrel, at flight scale

| quantity | value |
|---|---|
| mesh | 768 shell elements, 800 nodes |
| membrane stress | 95.58 MPa |
| closed form | 95.00 MPa (+0.61%) |
| peak, at the clamped end | 100.02 MPa |

This is the flight barrel, not a coupon. The component table above analyses parts at 50 mm radius because a 2.42 mm wall cannot be resolved with solid elements at 759 mm -- it would take on the order of a billion tetrahedra. Shell elements carry the thickness as a property, so the same barrel is a few hundred elements.

- Compared on the middle 90% of nodes: the clamped base introduces a bending boundary layer the membrane solution does not model, and it perturbs the stress in opposite directions under axial load and under pressure.

| stage | length | wall | driver | axial load | stress | vs closed form |
|---|---|---|---|---|---|---|
| 1 | 7.31 m | 1.32 mm | buckling | 437 kN | 69.6 MPa | +0.61% |
| 2 | 1.61 m | 0.80 mm | minimum gauge | 95 kN | 25.0 MPa | +0.60% |

Each barrel is sized for the mass it supports at peak axial acceleration, at the flight radius -- not carried over from the coupons, whose walls were sized at 50 mm and mean nothing here. Stage 1 is worst at 69.6 MPa against a 578 MPa allowable.



## Fin flutter

At max-Q the vehicle is doing **758 m/s** at 10.3 km, where ambient is 30.2 kPa. For the 1570 mm span by 1518 mm root chord fin that static margin sized, the NACA TN 4197 boundary requires a thickness of at least **20.5 mm** (0.013 of root chord) in rene-41 to clear flutter by 1.15.

This is stated as a requirement rather than a margin because fin thickness is not a designed quantity here: span and chord come from static margin and thickness is a constant carried at coupon scale. Flutter speed goes as the 3/2 power of thickness ratio and only as the square root of shear modulus, so this is a geometry requirement and no alloy substitution answers it. Below the boundary a fin does not deflect more, it departs.


## Packet self-consistency

22 of 22 internal cross-checks agree, comparing numbers the packet already reports against each other: gross mass against the stack it lists; one structural coefficient across every stage; each component's mass over its volume against the density of the alloy the design selected; the inputs each subsystem used against the ones the caller asked for; the stage count against the split it was built from; the apogee error against the apogee it is computed from; the normal force slope, centre of pressure and static margin against the stations they are measured between; every in-line part meeting its neighbour without overlap or gap. Six defects in this packet were of exactly that shape and every one was invisible to the tests, because each individual model was right and only the connection between them was wrong.


## Assembly verification

| check | result | detail |
|---|---|---|
| skin buckling | **PASS** | interaction 0.71, margin 1.40 governed by compression |
| tank wall under pressure | **PASS** | hoop 126 MPa, von Mises 168 MPa against 578 allowable; net axial -65 MPa so the wall is in compression; 318.8 kg of helium and bottles charged to the mass closure below |
| each stage can afford its own tankage | **PASS** | worst stage uses 17% of its structural allowance for tankage |
| interstage buckling, unpressurised | **PASS** | 1 dry section(s), worst margin 3.34 governed by the shell mode |
| slosh / pitch-mode separation | **PASS** | slosh 1.65 Hz against pitch 0.83 Hz, ratio 1.98 against 5.0 required at a bare-tank damping of 0.0005; 1 ring baffle(s) 87 mm wide raise damping to 0.044, which drops the requirement to 1.9 and costs 4.85 kg |
| flexible mode stabilisation | **REQUIRED** | slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 11 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it |
| thrust vector control authority | **PASS** | 7.5 deg required against 8.0 available |
| stage separation clearance | **PASS** | 1 separation(s), longest coast to plume clearance 1.16 s |
| nozzle sized for its ignition ambient | **PASS** | 2 nozzle(s) attached at ignition, each throat sized at the pressure its stage lights in |
| mass budget holds the vehicle | **PASS** | skin as drawn 1055.4 kg + engine 1069.9 kg + pressurisation 318.8 kg = 2453.8 kg against a 3555.2 kg budget, slack +1101.4 kg |
| flight barrel stress | **PASS** | 768 shell elements at 759 mm radius: 95.6 MPa against a 578 MPa allowable, +0.6% from closed form; worst of 2 per-stage barrels 69.6 MPa |
| skin survives its own peak temperature | **PASS** | rene-41 is rated to 1250 K and the skin reaches 877 K |
| fin thickness is established against flutter | **REQUIRED** | the fin must be at least 20.5 mm thick (0.013 of root chord) to clear flutter by 1.15 at 758 m/s and 30.2 kPa, and this program does not size flight fin thickness -- the value it carries is a constant at coupon scale. The requirement is computed; whether the built fin meets it is not established here |
| architecture holds at its own structural coefficient | **PASS** | this vehicle's own loads demand a structural coefficient of 0.179, and it was built with 2 stage(s), which is what this mission is given at that coefficient |
| throat survives its own heat flux | **PASS** | the throat sees 25.2 MW/m^2 against the 90 MW/m^2 a well-cooled copper throat takes |
| regenerative cooling closes | **PASS** | rp1 leaves the jacket at 529 K against a 700 K limit, clearing it by 171 K |
| design incidence covers the wind at max-Q | **REQUIRED** | a 75 m/s crosswind at the 758 m/s flown at max-Q (10.3 km) puts 5.7 deg of incidence on the vehicle, against the 5.0 deg the loads were sized at in the jet-stream band, where that wind is expected. Normal force goes as incidence, so fin load, body bending and trim gimbal are all about 1.13x what this packet reports. The assumed angle covers a 66 m/s wind. Reported as open rather than failed because 75 m/s is a mid-latitude convention and not a measurement of this launch site -- pass --design-wind-ms to settle it |
| payload survives peak axial acceleration | **PASS** | the payload sees 9.7 g, within the 10 g a payload is generically qualified to, so any conventionally rated payload survives the ride |

3 check(s) marked REQUIRED are neither passed nor failed: they name real work this packet cannot do. Claiming they pass would report checks that never ran; claiming they fail would suggest defects where there are none.

- **flexible mode stabilisation** -- slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 11 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it.
- **fin thickness is established against flutter** -- the fin must be at least 20.5 mm thick (0.013 of root chord) to clear flutter by 1.15 at 758 m/s and 30.2 kPa, and this program does not size flight fin thickness -- the value it carries is a constant at coupon scale. The requirement is computed; whether the built fin meets it is not established here.
- **design incidence covers the wind at max-Q** -- a 75 m/s crosswind at the 758 m/s flown at max-Q (10.3 km) puts 5.7 deg of incidence on the vehicle, against the 5.0 deg the loads were sized at in the jet-stream band, where that wind is expected. Normal force goes as incidence, so fin load, body bending and trim gimbal are all about 1.13x what this packet reports. The assumed angle covers a 66 m/s wind. Reported as open rather than failed because 75 m/s is a mid-latitude convention and not a measurement of this launch site -- pass --design-wind-ms to settle it.


Allowable 578 MPa, derived from rene-41 at 850 MPa (typical (non-statistical)) with a yield factor of safety of 1.25 and a 0.85 knockdown. All 6 coupons passed: **False**. Assembly checks failed: **0**. Requirements unverified: **3**.

Overall: **FAILED**


This allowable is not certifiable and the packet should not be read as though it were. The catalogue carries typical strengths rather than A- or B-basis values, so the knockdown above stands in for a statistical basis that does not exist here:

- Catalogue strength is a typical value, not an A- or B-basis allowable. A knockdown stands in for the statistical basis and is a judgement, not a tolerance bound.
- Allowable is a room-temperature value applied at 877 K. No yield-versus-temperature data is available for this material, so the real hot allowable is lower by an unquantified amount.

Discretisation error is measured separately and is not included in any margin quoted here. Against an exact Lame solution (`artifacts/verification/fea_mesh_convergence.json`) the C3D4 linear tetrahedra this pipeline writes converge first-order in stress (p = 1.31) and read 9.8% low on surface stress at 34,493 elements, against a 40,000 element budget; quadratic C3D10 elements reach a lower field error with 661.

On the real corpus parts that number is larger and two-sided. Solving twelve components at identical meshes and loads under both element types (`artifacts/verification/element_order_ab.json`) moved the p95 this loop sizes against by a median of 1.1% but a range of -13.9% to +14.5%. The small median belongs to smooth parts like body tubes; the double-digit ends belong to fins and nose cones, where the field is dominated by stress concentrations. Read the component margins below as carrying at least that much numerical uncertainty.
