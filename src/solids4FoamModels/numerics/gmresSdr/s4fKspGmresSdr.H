/*---------------------------------------------------------------------------*\
Description
    RESEARCH (opt-in): registration of the GMRES-SDR KSP (-ksp_type
    s4f_gmres_sdr). See gmresSdrCore.H and s4fKspGmresSdr.C.
\*---------------------------------------------------------------------------*/
#ifndef s4fKspGmresSdr_H
#define s4fKspGmresSdr_H
#include <petscksp.h>
extern "C" PetscErrorCode s4fKspGmresSdrRegister(void);
#endif
