using Aqua
using ContinuousStatePopulationDynamics
using Test

@testset "Aqua quality checks" begin
    Aqua.test_all(ContinuousStatePopulationDynamics)
end
