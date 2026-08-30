# Design packet

**Specification:** deliver 100 kg payload to 300 km apogee using lox/rp1 at 55 bar chamber pressure

## Architecture

- mission needs about 3.20 km/s; at Isp 325 s a single stage would need mass ratio 2.73
- that exceeds the 2.70 a stage can close, so at least 2 stages are required
- 2 stage(s) closes the mission at 520.7 kg gross; simpler architectures are preferred so this is selected

## Structural mass closure

Designed at a structural coefficient of **0.229**. Solving it as a fixed point -- size the vehicle, size its walls from the resulting loads, recompute the coefficient, repeat -- converges to **0.229**.


## Vehicle: 2 stage(s)

| stage | propellant | structure | expansion |
|---|---|---|---|
| 1 | 162.06 kg | 48.30 kg | 12 |
| 2 | 162.06 kg | 48.30 kg | 30 |

payload 100.0 kg, gross 520.7 kg


**What sets the wall thicknesses.** 2 of 6 components are at minimum gauge rather than sized by strength, carrying 30% of the analysed structural mass. Those walls cannot be thinned -- they are already as thin as the process allows -- so a structural coefficient above flown practice is partly a consequence of building a small vehicle rather than a design fault. The levers that remain are fewer stages, a larger vehicle, or a material with a lower minimum gauge; thinning walls is not one of them.


At minimum gauge: nose cone, fin set.


**Structure against flown hardware.** Stage 1 structural coefficient is 0.2296. Ten flown stages from Saturn V's S-IC to Electron's first stage span 0.036 to 0.118, median 0.080. Above the flown range 0.036-0.118, by 94%. The reference set contains no stage below 10200 kg wet and this one is 210 kg, so a heavier fraction is expected: tank mass follows area while propellant follows volume. The comparison is an extrapolation and does not by itself indicate an error. Reference figures are secondary-source and unverified against primary mass statements; treat as a regime check, not a validation.


| stage 1 structure | mass | share |
|---|---|---|
| shell | 4.9 kg | 10% |
| engine | 39.1 kg | 77% |
| plumbing, avionics and fixed | 6.6 kg | 13% |

engine is 77% of stage structure. The engine is sized at thrust over g0 times a thrust-to-weight of 60, which is below every engine in the flown table (66 to 183, median 82), and it is the single largest term. The wall driver is **minimum gauge**, so stiffening it would add mass without adding capability -- stringers buy buckling resistance and a gauge-limited wall has none to buy. This matters because the obvious reading of a heavy coefficient is that the structure needs improving, and for this vehicle the structure is already as thin as the process allows.

## Mission verification

Flown apogee **299.1 km** against 300 km requested (**0.3%** error); downrange 13.0 km, max-Q 128.9 kPa, separations 19.2 s.

Peak axial acceleration **6.3 g** (stage 1 4.7 g, stage 2 6.3 g). This is what sizes the structure, and it is a property of the architecture rather than a choice: thrust is held while mass falls, so acceleration climbs through each burn.


## Nozzle

| quantity | value |
|---|---|
| throat / exit radius | 29.3 / 101.6 mm |
| area ratio | 12.0 |
| contour | 80% bell, 216 mm long, exiting at 9 deg |
| divergence efficiency | 0.9938 |
| wall / mass | 1.50 mm, 1.25 kg of Inconel |

The contour is a quadratic pinned by four constraints that are all given or forced -- throat radius, the exit radius the area ratio demands, and the flow angle at each end -- so nothing about it is read off a chart. Its shape now has a consequence: divergence loss multiplies thrust, and a 25 degree exit would cost 4.7% of specific impulse against this one's 0.6%. The wall is offset along the surface normal, so it is constant-thickness sheet rather than thinning where the contour is steep.

## Thermal

| quantity | value |
|---|---|
| throat diameter | 58.7 mm |
| throat heat flux | 35.1 MW/m^2 at a 800 K wall |
| adiabatic wall temperature | 3563 K |
| total heat into the walls | 1651 kW, 2.49% of exhaust power |
| regenerative cooling | rp1 rises 319 K to 619 K (limit 700 K) |
| cooling closes | **yes**, margin +81 K |

Gas properties are the real equilibrium mixture's -- Prandtl 0.591, Reynolds 1.81e+06 -- not a textbook value for air. The convective correlation is the standard turbulent form; what makes it checkable is its scalings, and heat flux is asserted to go as throat diameter to the -0.200 and chamber pressure to the 0.8. The cooling check is an energy balance and involves no correlation at all.
| peak skin temperature | 660 K at 42.0 km |

> The skin reaches 660 K, past the 420 K service limit of al-6061-t6, which is what this design selected. The vehicle needs thermal protection or a trajectory that spends less time fast in thick air; no catalogued alloy is left to upgrade to. This is a radiation-equilibrium steady state and the vehicle passes through quickly, so it is an upper bound rather than what the structure actually reaches.
## Component verification

| component | load case | load | wall | driver | buckling margin | shell p95 | p99 | peak | 1st mode | mass | Izz | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nose cone | drag plus normal force at max-Q, 1.5 ultimate | 212 N | 0.80 mm | minimum gauge | 570.07x | 1.7 MPa | 2 | 4 MPa | 2948 Hz | 28 g | 2.11e-05 | PASS |
| thrust structure | engine thrust into the aft ring | 29873 N | 1.48 mm | strength | 15.07x | 163.6 MPa | 257 | 586 MPa | 6608 Hz | 31 g | 2.26e-05 | PASS |
| fin set | one fin's share of fin normal force at 5 deg, 1.5 ultimate | 200 N | 0.80 mm | minimum gauge | 605.63x | 12.0 MPa | 26* | 162 MPa | 1118 Hz | 47 g | 4.34e-05 | PASS |
| stage 1 tank | carries 162.1 kg propellant at 4.7 g | 23922 N | 1.18 mm | strength | 11.74x | 135.3 MPa | 173 | 380 MPa | 2459 Hz | 64 g | 4.73e-05 | PASS |
| interstage 1/2 | transmits lower-stage thrust to the stage above | 23922 N | 1.18 mm | strength | 11.74x | 152.4 MPa | 200 | 473 MPa | 4756 Hz | 31 g | 2.28e-05 | PASS |
| stage 2 tank | carries 162.1 kg propellant at 6.3 g | 19140 N | 1.03 mm | strength | 11.01x | 129.2 MPa | 151 | 226 MPa | 2474 Hz | 52 g | 3.22e-05 | PASS |

## Coupon stack (what was analysed)

The six analysed parts stacked nose-forward: 0.496 m in 6 sections, 253 g of structure, centre of gravity 0.234 m from the aft end, Ixx 5.223e-03 and Izz 2.019e-04 kg m^2.

These are **coupons, not the vehicle**. Body radius is clamped to 50 mm so the parts stay meshable, while this mission's reference diameter is 442 mm -- a factor of 8.0 in radius, so the coupons carry 253 g against the 97 kg of structure the planner sized. The stresses and modes above are about representative sections; the mass properties that describe the flight vehicle are below.

## Flight vehicle

| quantity | value |
|---|---|
| length | 2.51 m |
| diameter | 442 mm |
| wet mass | 520.7 kg |
| centre of gravity from aft end | 1.274 m (51% of length) |
| pitch/yaw inertia Ixx | 284.9 kg m^2 |
| roll inertia Izz | 12.7 kg m^2 |

## Flight loads on the assembly

| quantity | value |
|---|---|
| load case | max-Q 128.9 kPa at 5 deg incidence |
| aerodynamic side load | nose 3.5 kN + fins 6.7 kN |
| peak bending moment | 1.7 kN m at 1.09 m from aft (44% of length) |
| skin stress at that station | axial 16.6 + bending 14.1 = **30.6 MPa** on a 0.80 mm wall |
| that wall | sized here for the flight loads at 221 mm radius, driven by **minimum gauge** -- not carried over from the coupons, which are built at a clamped radius |
| margin against 188 MPa allowable | 6.13 |
| load set closes | shear -7.55e-13 N, moment 7.24e-02 N m -> **True** |

The load set is checked for closure rather than assumed to balance: a free vehicle must return shear and moment to zero at its aft end, and a distribution that does not still draws a smooth and entirely plausible moment curve.


## Skin buckling

| quantity | value |
|---|---|
| radius over thickness | 277 |
| classical critical stress | 152.4 MPa (a perfect cylinder; no real shell reaches it) |
| knockdown, compression / bending | 0.418 / 0.528 (NASA SP-8007) |
| allowable, compression / bending | 63.6 / 80.4 MPa |
| interaction R_c + R_b | 0.44 (must not exceed 1) |
| buckling margin | **2.30**, governed by compression |
| yield margin for comparison | 6.1 |

Buckling governs. The yield margin of 6.1 overstates the real one by a factor of 2.7, and every component margin in the table above is a yield margin computed the same way.

- Internal pressure is not credited. A pressurised tank buckles at a substantially higher stress than this, so the result is conservative for a tank and correct as written for an unpressurised interstage.


## Tank pressurisation

| stage | tank volume | ullage | helium | bottle | domes | total |
|---|---|---|---|---|---|---|
| 1 | 0.159 m3 | 311 kPa | 0.15 kg | 1.51 kg | 2.66 kg | **4.32 kg** |
| 2 | 0.159 m3 | 311 kPa | 0.15 kg | 1.51 kg | 2.25 kg | **3.91 kg** |

That is **8.2 kg** the mass budget above does not carry, 1.58% of gross and 8% of the payload it is competing with. The structural coefficient absorbs it only in the sense that a lumped number absorbs anything.

| membrane stress in the tank wall | value |
|---|---|
| hoop, p r / t | **129.0 MPa** tension |
| axial from the end domes, p r / 2t | 64.5 MPa tension |
| axial from flight loads | 16.6 MPa compression |
| bending at the peak station | 14.1 MPa |
| net axial | **+33.9 MPa** |
| von Mises, biaxial membrane | 115.9 MPa against 188 allowable |

- hoop is 4.2x the combined flight stress the wall was sized against: internal pressure, not flight loads, is the dominant membrane load on this tank

- the pressurised tank wall is in net axial tension, so it has no compressive buckling mode at this condition. That does not retire the buckling case, it scopes it: the relief lasts exactly as long as the pressure does. A tank is dry on the pad before pressurisation, dry in transport and handling, and dry once its stage is spent, and it must not fold in any of those. The interstages are dry throughout, carry the same axial load with no pressure to relieve them, and this packet does not analyse them separately

- tanks sized by volume: 0.101 m3 liquid oxygen + 0.058 m3 RP-1 at O/F 2.45

- helium is 0.15 kg in a 1.51 kg bottle, 1.03% of the propellant it pressurises

- tank ends are 2.66 kg across 4 domes at 0.80 mm, set by minimum gauge rather than by pressure -- the membrane requirement is only 0.275 mm

- net positive suction head of 20 m is ASSUMED from flown practice, not derived -- this project designs no pump

- liquid oxygen: acceleration supplies 14 kPa of the 224 kPa suction head

- The pressure terms above assume a closed tank with end domes, which is what a stage tank is. The shell model in the barrel section deliberately uses the open-ended reference p r / t with no axial term, because the thing it meshes is an open barrel. Both are right about their own subject and they are not the same subject: the axial relief below belongs to the tank, not to the barrel that was solved.


- pressure-fed tanks would need 72 bar and weigh 74 kg against 3 kg pump-fed, 22x -- the architecture is decided by the tank, not chosen


| stage | structural allowance | tankage needed | share | break-even dome gauge | affordable |
|---|---|---|---|---|---|
| 1 | 48.3 kg | 4.3 kg | **9%** | 14.04 mm | **True** |
| 2 | 48.3 kg | 3.9 kg | **8%** | 16.59 mm | **True** |

The verdict rests on a 0.80 mm minimum dome gauge, which is an assumption about welding and handling rather than a derived quantity -- the membrane requirement at this pressure is under a fifth of a millimetre. The break-even column is what that gauge would have to be for each stage to fit, so a reader can weigh the finding against the assumption instead of taking it on trust.


## Interstages: the structure with nothing in it

| section | length | load | stress | shell margin | column margin | Batdorf Z | governs |
|---|---|---|---|---|---|---|---|
| interstage 1/2 | 137 mm | 14.3 kN | 12.8 MPa | **2.66** | 68990 | 101 | shell |

- interstage 1/2: carries 310 kg at 4.7 g, the peak of the stage below it

- interstage 1/2: Batdorf Z = 101, comfortably above 100: the long-cylinder buckling stress applies

- interstage 1/2: bending at its own station (1.03 m from aft) is 14.0 MPa, read from the solved moment curve rather than taken as zero or as the peak

These margins are at the **sized** wall of 0.80 mm, not the 3.0 mm representative gauge the CAD is drawn at. That is the conservative choice by a wide margin: buckling margin goes as t squared, so the drawn geometry would read about 14x these numbers. The conclusion does not depend on which wall a reader believes, which is the only reason it is safe to have two.


The column mode is Euler's pi^2 E I / (kL)^2 with I = pi r^3 t, at pinned ends. It is here because the shell check takes no length and so cannot see a tube that bows as a whole rather than folding locally -- on these short interstages it is nowhere near governing, which is a result and not a reason to have skipped it.


## Bending modes of the assembly

| quantity | value |
|---|---|
| first elastic bending mode | **53.5 Hz** free-free |
| next modes | 148.3 Hz, 290.7 Hz, 479.9 Hz |
| rigid-body modes found | 2 (a free planar beam has exactly 2) -> **True** |
| section | 0.80 mm wall at 221 mm radius, E 69 GPa |

Control bandwidth has to sit well below 53.5 Hz -- the usual allowance is a factor of five to ten -- or the autopilot drives the structure instead of steering it. This packet does not size a control system, so that comparison is left open rather than claimed as satisfied.


## Propellant slosh

| tank | fill | slosh mode | participating mass | vs first bending |
|---|---|---|---|---|
| stage 1 | 90% | 3.05 Hz | 16 kg (11% of liquid) | ratio 0.057 |
| stage 1 | 50% | 3.05 Hz | 16 kg (19% of liquid) | ratio 0.057 |
| stage 1 | 20% | 2.95 Hz | 15 kg (46% of liquid) | ratio 0.055 |
| stage 2 | 90% | 3.05 Hz | 16 kg (11% of liquid) | ratio 0.057 |
| stage 2 | 50% | 3.05 Hz | 16 kg (19% of liquid) | ratio 0.057 |
| stage 2 | 20% | 2.95 Hz | 15 kg (46% of liquid) | ratio 0.055 |

Closest approach to the first bending mode is a ratio of 0.057 -- separated by more than an octave.

Structural coupling is not a concern at these frequencies. Control coupling may still be: the slosh modes here sit at a few hertz, which is where launch vehicle control bandwidth normally lives, and this packet does not size a control system. Baffles are not modelled.


## Control authority

| quantity | value |
|---|---|
| condition | max-Q 128.9 kPa at 5 deg incidence |
| aerodynamic moment about the CG | 4.0 kN m |
| thrust x gimbal arm | 23.0 kN x 1.27 m |
| gimbal deflection required | **7.9 deg** |
| assumed available | 8.0 deg (typical production engine, not a hardware specification) |
| authority | **True** (utilisation 0.99) |

- The vehicle is statically stable, so this deflection is spent overcoming its own fins rather than correcting an instability. Larger fins buy static margin and cost control authority.

| frequency | value |
|---|---|
| rigid-body pitch (weathercock) at max-Q | 2.03 Hz |
| stage 1 slosh at max-Q | 3.05 Hz |
| ratio | **1.50** |
| first bending | 53.5 Hz |
| usable control band | No usable band: flying the vehicle needs at least 6.08 Hz while the slosh caps bandwidth at 0.61 Hz. The slosh lies inside the required band rather than above it, so added damping cannot open it: this needs a notch filter at that frequency, hardware that moves the mode, or an autopilot designed to fly through it. |
| lowest flexible mode / rigid-body mode | **1.50** |
| verdict robust to the separation rules | **True** |

The verdict holds across every rigid-body margin from 1.5 to 3 and every flexible separation from 1.5 to 5, so it is a property of the vehicle rather than of the factors chosen. The lowest flexible mode sits at 1.50 times the rigid-body mode; below about 3 there is no bandwidth that dominates one without exciting the other.


**The separation needs baffles.** At the bare-tank damping of 0.0005 the rule is 5.0x and this vehicle has 1.50x. 1 ring baffle(s) 29 mm wide raise damping to 0.053 -- a factor of 106 -- which takes the requirement to 1.5x, below what the vehicle already has, for 0.15 kg.


This verdict previously used a coincidence window, passing anything outside 0.8 to 1.25 while the criterion the damping actually implies sat unused in the module next to it.


**Baffles cannot close this.** the control bandwidth this vehicle needs (6.08 Hz) is above its slosh frequency (3.05 Hz), so the mode lies inside the control band rather than above it. Baffles add damping but do not move the frequency, so no baffle closes this. It needs a notch filter at the slosh frequency, a tank that sloshes elsewhere, or an autopilot designed to fly through the mode


| mode | frequency | vs crossover | stabilisation |
|---|---|---|---|
| slosh | 3.05 Hz | 0.50x | **phase** |
| first bending | 53.49 Hz | 8.80x | **gain** |

slosh sits below crossover and must be phase stabilised: the control design has to model it rather than filter it out. Standard practice, and not something this packet can verify, since it does not design a control system.


**Static margin was traded for control authority.** Fins sized purely for stability left the engine short of gimbal; the loop searched downward until it could steer.

| target margin | fin span | CNa | gimbal needed | ok |
|---|---|---|---|---|
| 1.50 cal | 451 mm | 10.03 /rad | 23.17 deg | no |
| 1.40 cal | 409 mm | 8.97 /rad | 19.16 deg | no |
| 1.30 cal | 375 mm | 8.10 /rad | 15.99 deg | no |
| 1.20 cal | 346 mm | 7.39 /rad | 13.41 deg | no |
| 1.10 cal | 321 mm | 6.80 /rad | 11.27 deg | no |
| 1.00 cal | 299 mm | 6.29 /rad | 9.47 deg | no |
| 0.90 cal | 280 mm | 5.85 /rad | 7.92 deg | yes |

Fins resized for 0.90 calibers of static margin, down from 1.50, so the engine can trim the vehicle at max-Q within 8.0 degrees.



## Stage separation

| separation | spent | upper | closing rate | coast to clear |
|---|---|---|---|---|
| 1/2 | 48.3 kg | 310.4 kg | 1.39 m/s | **0.48 s** |

Plume clearance is taken as 1.5 body diameters (0.66 m), because a vacuum plume spreads well beyond the nozzle that produced it. Tip-off and plume impingement on the spent stage are not modelled; this answers only whether the gap opens fast enough.


## Nozzle against its own ambient

| stage | expansion | sized at | ignites at | separation limit | attached |
|---|---|---|---|---|---|
| 1 | 12 | 101.33 kPa | 0.0 km, 101.33 kPa | 15.1 | **True** |
| 2 | 30 | 0.00 kPa | 8.0 km, 39.63 kPa | 31.2 | **True** |

| stage | thrust-to-weight asked | flown | error |
|---|---|---|---|
| 1 | 4.50 | 4.50 | +0.0% |
| 2 | 3.00 | 2.65 | -11.6% |

- stage 2 nozzle is marginally attached: eps 30 against a limit of 31.2, a 0.96 utilisation. The separation criterion is itself good to about 25%, so this is inside its uncertainty

- stage 2 was sized for a thrust-to-weight of 3.00 and flies at 2.65, -12%. The throat was sized at 0.00 kPa for a stage that ignites at 8 km, where ambient is 39.63 kPa

The separation limit is the same `separation_limited_ratio` the trajectory integrator uses, not a second copy of the criterion: a check that re-derives the physics it checks will agree with itself and drift from the model.


## Stability

| quantity | value |
|---|---|
| fin span (each of 4) | 279 mm |
| fin root / tip chord | 442 / 221 mm, sweep 265 mm |
| fin drag, absent from the flown trajectory | Cd 0.0157 on body frontal area, **4%** of the body's 0.420 |
| fin planform vs body frontal area | 2.4x |

The apogee under mission verification is a finless vehicle's. Adding this drag costs roughly 1% of apogee, about 23 kg of gross mass to recover -- small against the other uncertainties here, and always in the optimistic direction. Interference drag where the fins meet the body is not included. It is real and positive, so this is a floor on fin drag rather than an estimate of it. Skin friction uses a single representative coefficient of 0.003; the true value varies by about a factor of two across an ascent.

| centre of pressure | 0.876 m from aft |
| centre of gravity | 1.274 m from aft |
| static margin | 0.90 calibers (target 0.9, sized for liftoff) |
| normal force slope | nose 2.00 + fins 3.85 = 5.85 /rad |

| burn state | vehicle mass | centre of gravity | static margin |
|---|---|---|---|
| liftoff | 520.7 kg | 1.274 m | 0.90 cal |
| stage 1 burnout | 358.7 kg | 1.616 m | 1.67 cal |

Fins are sized by solving for the span that meets the margin, not assumed and then checked. The nose centre of pressure comes from slender-body theory as L - V/A_base, which needs only the nose volume and reproduces the exact families (cone 2L/3, von Karman L/2) to the last digit. The fin set is Barrowman, whose CN_alpha converges onto Jones' slender-wing result pi AR/2 as aspect ratio goes to zero and whose unswept-rectangular centre of pressure is exactly the quarter chord -- two limits with known answers, which is what makes its constants checkable rather than merely quoted.

## Assembly

The vehicle built as geometry: 3.21 m over 9 parts, 9 of them exported to STEP under `cad/`.

| part | kind | station | length | mass |
|---|---|---|---|---|
| nozzle | revolve | -0.216 m | 216 mm | 0.42 kg |
| stage 1 tank | shell | 0.000 m | 1033 mm | 11.55 kg |
| fin 1 | extrude | 0.111 m | 442 mm | 1.40 kg |
| fin 2 | extrude | 0.111 m | 442 mm | 1.40 kg |
| fin 3 | extrude | 0.111 m | 442 mm | 1.40 kg |
| fin 4 | extrude | 0.111 m | 442 mm | 1.40 kg |
| interstage 1/2 | loft | 1.033 m | 137 mm | 1.41 kg |
| stage 2 tank | shell | 1.170 m | 1221 mm | 12.55 kg |
| nose cone | revolve | 2.391 m | 814 mm | 6.52 kg |

### Does the mass budget hold the vehicle?

| term | mass |
|---|---|
| skin, as drawn | 38.1 kg |
| engine, from liftoff thrust at T/W 60 | 39.1 kg |
| pressurisation, helium and bottles | 8.2 kg |
| thermal protection and slosh baffles | 0.3 kg |
| accounted for | 85.7 kg |
| structural budget | 96.6 kg |
| slack | +10.9 kg |

> The budget holds, with 10.9 kg left for plumbing, avionics, tank domes and separation hardware -- none of which the geometry draws.

Stage lengths come from propellant volume at LOX/RP-1 bulk density and each stage is a uniform cylinder of its wet mass -- coarse, since a real stage has domes, a dry engine at one end and a moving liquid level, but built only from numbers the planner produced, and the wet mass reproduces the planner's gross of 520.7 kg. Pitch inertia is 22x roll, as it must be for a long thin vehicle.

Sizing is on p95. Across a 16x mesh refinement on one part the median moved 2.8%, p95 13.8%, p99 36.6% and the peak 268% -- p99 is not stable enough to design against at the mesh densities this loop can afford, because with ~1,200 nodes its top percent is a dozen nodes all on the same corner. A starred p99 marks a part whose p99 exceeds twice its p95: that is a stress concentration wanting a fillet or a doubler, not a wall that wants thickening. The peak column never converges and is shown only to locate it.

Wall thickness and buckling margin size the thin shell; the shell FEA column is CalculiX on that same hollow geometry, so the meshed part is the part being designed rather than a solid billet with the same outer dimensions. The 1st mode column is a CalculiX *FREQUENCY solve on that same mesh, clamped at the aft face: it is what a static check cannot see, and it is the quantity a flutter or coupled-loads assessment starts from. Mass and Izz are computed on that same solid, exact for the geometry, in kg and kg m^2 about the centroid.

## Are these margins bigger than their own error bars?

| check | margin | outside measured uncertainty |
|---|---|---|
| tank wall under pressure | 1.620 | **True** |
| skin buckling | 2.300 | **True** |
| interstage buckling, unpressurised | 2.660 | **True** |

Every passing margin clears its allowable by more than the 14.5% this project has measured between element orders, so no verdict here rests on numerical noise.


## Flight barrel, at flight scale

| quantity | value |
|---|---|
| mesh | 768 shell elements, 800 nodes |
| membrane stress | 16.66 MPa |
| closed form | 16.55 MPa (+0.62%) |
| peak, at the clamped end | 17.39 MPa |

This is the flight barrel, not a coupon. The component table above analyses parts at 28 mm radius because a 0.80 mm wall cannot be resolved with solid elements at 221 mm -- it would take on the order of a billion tetrahedra. Shell elements carry the thickness as a property, so the same barrel is a few hundred elements.

- Compared on the middle 90% of nodes: the clamped base introduces a bending boundary layer the membrane solution does not model, and it perturbs the stress in opposite directions under axial load and under pressure.

| stage | length | wall | driver | axial load | stress | vs closed form |
|---|---|---|---|---|---|---|
| 1 | 1.03 m | 0.80 mm | minimum gauge | 19 kN | 17.3 MPa | +0.63% |
| 2 | 1.03 m | 0.80 mm | minimum gauge | 6 kN | 5.6 MPa | +0.63% |

Each barrel is sized for the mass it supports at peak axial acceleration, at the flight radius -- not carried over from the coupons, whose walls were sized at 28 mm and mean nothing here. Stage 1 is worst at 17.3 MPa against a 188 MPa allowable.



## Packet self-consistency

22 of 22 internal cross-checks agree, comparing numbers the packet already reports against each other: gross mass against the stack it lists; one structural coefficient across every stage; each component's mass over its volume against the density of the alloy the design selected; the inputs each subsystem used against the ones the caller asked for; the stage count against the split it was built from; the apogee error against the apogee it is computed from; the normal force slope, centre of pressure and static margin against the stations they are measured between; every in-line part meeting its neighbour without overlap or gap. Six defects in this packet were of exactly that shape and every one was invisible to the tests, because each individual model was right and only the connection between them was wrong.


## Assembly verification

| check | result | detail |
|---|---|---|
| skin buckling | **PASS** | interaction 0.44, margin 2.30 governed by compression |
| tank wall under pressure | **PASS** | hoop 129 MPa, von Mises 116 MPa against 188 allowable; net axial +34 MPa so the wall is in tension; 8.2 kg of helium and bottles charged to the mass closure below |
| each stage can afford its own tankage | **PASS** | worst stage uses 9% of its structural allowance for tankage |
| interstage buckling, unpressurised | **PASS** | 1 dry section(s), worst margin 2.66 governed by the shell mode |
| slosh / pitch-mode separation | **PASS** | slosh 3.05 Hz against pitch 2.03 Hz, ratio 1.50 against 5.0 required at a bare-tank damping of 0.0005; 1 ring baffle(s) 29 mm wide raise damping to 0.053, which drops the requirement to 1.5 and costs 0.15 kg |
| flexible mode stabilisation | **REQUIRED** | slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 9 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it |
| thrust vector control authority | **PASS** | 7.9 deg required against 8.0 available |
| stage separation clearance | **PASS** | 1 separation(s), longest coast to plume clearance 0.48 s |
| nozzle sized for its ignition ambient | **FAIL** | stage 2 nozzle is marginally attached: eps 30 against a limit of 31.2, a 0.96 utilisation. The separation criterion is itself good to about 25%, so this is inside its uncertainty; stage 2 was sized for a thrust-to-weight of 3.00 and flies at 2.65, -12%. The throat was sized at 0.00 kPa for a stage that ignites at 8 km, where ambient is 39.63 kPa |
| mass budget holds the vehicle | **PASS** | skin as drawn 38.1 kg + engine 39.1 kg + pressurisation 8.2 kg = 85.7 kg against a 96.6 kg budget, slack +10.9 kg |
| flight barrel stress | **PASS** | 768 shell elements at 221 mm radius: 16.7 MPa against a 188 MPa allowable, +0.6% from closed form; worst of 2 per-stage barrels 17.3 MPa |
| skin survives its own peak temperature | **FAIL** | al-6061-t6 is rated to 420 K and the skin reaches 660 K -- 240 K beyond it. A reduced allowable does not describe an alloy that is not there at this temperature; the vehicle needs a more refractory skin or thermal protection |

1 check(s) marked REQUIRED are neither passed nor failed: they name real work this packet cannot do. Claiming they pass would report checks that never ran; claiming they fail would suggest defects where there are none.

- **flexible mode stabilisation** -- slosh below crossover; phase stabilisation required and not verified here -- peak amplification Q = 9 (broad); routine: the peak is low enough that a conventional autopilot with adequate phase margin rolls over it.


2 assembly-level check(s) failed while every component passed its own coupon test. The components are not wrong -- each one survives the load it was given. What fails is the vehicle they add up to, and no per-part analysis can see it.


Allowable 188 MPa, derived from al-6061-t6 at 276 MPa (typical (non-statistical)) with a yield factor of safety of 1.25 and a 0.85 knockdown. All 6 coupons passed: **True**. Assembly checks failed: **2**. Requirements unverified: **1**.

Overall: **FAILED**


This allowable is not certifiable and the packet should not be read as though it were. The catalogue carries typical strengths rather than A- or B-basis values, so the knockdown above stands in for a statistical basis that does not exist here:

- Catalogue strength is a typical value, not an A- or B-basis allowable. A knockdown stands in for the statistical basis and is a judgement, not a tolerance bound.
- Allowable is a room-temperature value applied at 660 K. No yield-versus-temperature data is available for this material, so the real hot allowable is lower by an unquantified amount.
- Service temperature 660 K exceeds the catalogue limit of 420 K for this material.

Discretisation error is measured separately and is not included in any margin quoted here. Against an exact Lame solution (`artifacts/verification/fea_mesh_convergence.json`) the C3D4 linear tetrahedra this pipeline writes converge first-order in stress (p = 1.31) and read 9.8% low on surface stress at 34,493 elements, against a 40,000 element budget; quadratic C3D10 elements reach a lower field error with 661.

On the real corpus parts that number is larger and two-sided. Solving twelve components at identical meshes and loads under both element types (`artifacts/verification/element_order_ab.json`) moved the p95 this loop sizes against by a median of 1.1% but a range of -13.9% to +14.5%. The small median belongs to smooth parts like body tubes; the double-digit ends belong to fins and nose cones, where the field is dominated by stress concentrations. Read the component margins below as carrying at least that much numerical uncertainty.
