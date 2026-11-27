/*---------------------------------------------------------------------------*\
Description
    RESEARCH (opt-in): registration of the GMRES-SDR KSP (-ksp_type
    s4f_gmres_sdr). See gmresSdrCore.H and s4fKspGmresSdr.C.
\*---------------------------------------------------------------------------*/
#ifndef s4fKspGmresSdr_H
#define s4fKspGmresSdr_H
#include <petscksp.h>
extern "C" PetscErrorCode s4fKspGmresSdrRegister(void);

//- RESEARCH (opt-in, any left-preconditioned KSP): accept convergence only
//  when the explicitly recomputed left-preconditioned residual
//  ||P^{-1}(b - A x)|| meets the KSP target ttol. Wraps the default test;
//  each check costs one A application and one P application (logged as
//  PETSc events S4F_TrueChk / S4F_TrueRej).
extern "C" PetscErrorCode s4fKspTrueAcceptSetUp(KSP ksp);
#endif
