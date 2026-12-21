namespace DefectVision.UI;

static class Program
{
    /// <summary>
    ///  The main entry point for the application.
    /// </summary>
    [STAThread]
    static void Main(string[] args)
    {
        // To customize application configuration such as set high DPI settings or default font,
        // see https://aka.ms/applicationconfiguration.
        ApplicationConfiguration.Initialize();
        if (args.Contains("--steel-test"))
        {
            using var test = new SteelForm();
            test.SmokeTest();
            return;
        }
        if(args.Contains("--steel-demo"))
        {
            var station=new SteelForm();
            station.Shown+=(_,_)=>station.Demo();
            Application.Run(station);
            return;
        }
        Application.Run(args.Contains("--steel") ? new SteelForm() : new Form1());
    }    
}