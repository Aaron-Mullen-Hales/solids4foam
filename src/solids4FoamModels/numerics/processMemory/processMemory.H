/*---------------------------------------------------------------------------*\
License
    This file is part of solids4foam.

    solids4foam is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by the
    Free Software Foundation, either version 3 of the License, or (at your
    option) any later version.

    solids4foam is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with solids4foam.  If not, see <http://www.gnu.org/licenses/>.

Namespace
    Foam::processMemory

Description
    Memory diagnostics: prints the memory of this process at a named stage,
        memory: <stage>: rss <MB>, footprint <MB>, peak footprint <MB>,
                peak rss <MB>
    (macOS: resident size and physical footprint from task_info - the
    footprint counts compressed pages and is what top and Activity Monitor
    show; Linux: VmRSS and VmHWM). Output only, and only if the environment
    variable S4F_MEMORY_DIAGNOSTICS is set to 1; otherwise report() does
    nothing.

\*---------------------------------------------------------------------------*/

#ifndef processMemory_H
#define processMemory_H

#include "messageStream.H"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace Foam
{
namespace processMemory
{

//- Diagnostics requested (S4F_MEMORY_DIAGNOSTICS=1)
inline bool enabled()
{
    static const bool on =
        std::getenv("S4F_MEMORY_DIAGNOSTICS")
     && std::strcmp(std::getenv("S4F_MEMORY_DIAGNOSTICS"), "1") == 0;
    return on;
}

//- Print the memory of this process at the named stage
inline void report(const char* stage)
{
    if (!enabled())
    {
        return;
    }

    const double MB = 1048576.0;
    double rss = -1, footprint = -1, peakFootprint = -1, peakRss = -1;

    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0)
    {
#ifdef __APPLE__
        peakRss = double(usage.ru_maxrss)/MB;           // bytes
#else
        peakRss = double(usage.ru_maxrss)*1024.0/MB;    // kB
#endif
    }

#ifdef __APPLE__
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if
    (
        task_info
        (
            mach_task_self(), TASK_VM_INFO,
            reinterpret_cast<task_info_t>(&info), &count
        ) == KERN_SUCCESS
    )
    {
        rss = double(info.resident_size)/MB;
        footprint = double(info.phys_footprint)/MB;
        peakFootprint = double(info.ledger_phys_footprint_peak)/MB;
    }
#else
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key)
    {
        double kB;
        if (key == "VmRSS:" && status >> kB) rss = kB/1024.0;
        else if (key == "VmHWM:" && status >> kB) peakRss = kB/1024.0;
    }
    footprint = rss;
    peakFootprint = peakRss;
#endif

    Info<< "memory: " << stage << ": rss " << label(rss) << " MB, footprint "
        << label(footprint) << " MB, peak footprint " << label(peakFootprint)
        << " MB, peak rss " << label(peakRss) << " MB" << endl;
}

} // End namespace processMemory
} // End namespace Foam

#endif

// ************************************************************************* //
