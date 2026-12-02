using JET
using ContinuousStatePopulationDynamics
using Test

@testset "JET static analysis" begin
    JET.test_package(
        ContinuousStatePopulationDynamics;
        target_modules = (ContinuousStatePopulationDynamics,),
        toplevel_logger = nothing,
    )
end
