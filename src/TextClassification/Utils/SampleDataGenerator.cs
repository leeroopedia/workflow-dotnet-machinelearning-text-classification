namespace TextClassification.Utils;

/// <summary>
/// Generates sample training data for demonstration purposes.
/// Produces a labeled text dataset for multiclass or binary classification.
/// </summary>
public static class SampleDataGenerator
{
    /// <summary>
    /// Generates a sample multiclass text classification dataset (topic categorization).
    /// Categories: Sports, Technology, Politics, Entertainment
    /// </summary>
    /// <param name="outputPath">Path to write the TSV file.</param>
    public static void GenerateMulticlassSample(string outputPath)
    {
        var directory = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var samples = new List<(string Label, string Text)>
        {
            // Sports
            ("Sports", "The team won the championship game in overtime with a last-second goal"),
            ("Sports", "The quarterback threw three touchdown passes in the first half"),
            ("Sports", "Tennis star advances to the semifinals after a grueling five-set match"),
            ("Sports", "The marathon runner set a new personal record at the city race"),
            ("Sports", "Basketball playoffs begin next week with top seeds facing off"),
            ("Sports", "The soccer league announced new transfer rules for the upcoming season"),
            ("Sports", "Olympic athletes prepare for the summer games with intensive training camps"),
            ("Sports", "The boxing match ended in a controversial split decision"),
            ("Sports", "Swimming world record broken at the national championships"),
            ("Sports", "The hockey team traded their star player for draft picks"),
            ("Sports", "Golf tournament postponed due to severe weather conditions"),
            ("Sports", "The cricket match was decided by a superb century from the opener"),
            ("Sports", "Rugby union announces expanded tournament format for next year"),
            ("Sports", "The cycling race featured a dramatic sprint finish on the final stage"),
            ("Sports", "Volleyball team clinches the division title with a straight-sets victory"),

            // Technology
            ("Technology", "The new smartphone features an advanced AI-powered camera system"),
            ("Technology", "Cloud computing adoption continues to grow among enterprise companies"),
            ("Technology", "Researchers develop a new algorithm for faster natural language processing"),
            ("Technology", "The latest software update fixes critical security vulnerabilities"),
            ("Technology", "Quantum computing breakthrough brings practical applications closer"),
            ("Technology", "Startup raises funding to develop autonomous delivery robots"),
            ("Technology", "Machine learning models achieve human-level performance on benchmarks"),
            ("Technology", "New programming language designed for concurrent distributed systems"),
            ("Technology", "Cybersecurity firm discovers a major vulnerability in popular framework"),
            ("Technology", "Virtual reality headset sales increase as content library expands"),
            ("Technology", "Database technology advances enable real-time analytics at scale"),
            ("Technology", "Open source community releases new version of popular web framework"),
            ("Technology", "Artificial intelligence assistant helps developers write better code"),
            ("Technology", "Blockchain technology finds new applications in supply chain management"),
            ("Technology", "Internet of things devices expected to reach billions this decade"),

            // Politics
            ("Politics", "The president signed the new infrastructure bill into law today"),
            ("Politics", "Lawmakers debate the proposed healthcare reform legislation"),
            ("Politics", "Election results show a shift in voter preferences across key districts"),
            ("Politics", "International summit addresses climate change and trade agreements"),
            ("Politics", "The senate committee held hearings on the new regulatory framework"),
            ("Politics", "Governor announces new education funding initiative for public schools"),
            ("Politics", "Diplomatic talks resume between the two countries after months of tension"),
            ("Politics", "Local council votes to approve the new urban development plan"),
            ("Politics", "Political party announces its platform for the upcoming election cycle"),
            ("Politics", "Supreme court ruling impacts environmental protection regulations"),
            ("Politics", "Foreign policy experts debate the implications of the new alliance"),
            ("Politics", "Tax reform proposal faces opposition from several key legislators"),
            ("Politics", "Minister outlines new immigration policy during press conference"),
            ("Politics", "Campaign fundraising reaches record levels ahead of primary elections"),
            ("Politics", "Bipartisan agreement reached on transportation spending package"),

            // Entertainment
            ("Entertainment", "The blockbuster movie earned over two hundred million on opening weekend"),
            ("Entertainment", "Popular streaming series renewed for a third season after record viewership"),
            ("Entertainment", "Music festival lineup announced featuring top international artists"),
            ("Entertainment", "Award-winning actor joins the cast of the highly anticipated sequel"),
            ("Entertainment", "New album from the rock band debuts at number one on the charts"),
            ("Entertainment", "Comedy special breaks streaming records with millions of viewers"),
            ("Entertainment", "Video game release generates massive sales and positive reviews"),
            ("Entertainment", "Broadway musical receives rave reviews from critics and audiences"),
            ("Entertainment", "Celebrity couple announces engagement at a charity gala event"),
            ("Entertainment", "Animation studio reveals details of upcoming feature film project"),
            ("Entertainment", "Television network unveils its fall lineup of new drama series"),
            ("Entertainment", "Indie film wins top prize at the international film festival"),
            ("Entertainment", "Podcast about true crime stories becomes the most downloaded show"),
            ("Entertainment", "Concert tour sells out arenas across multiple countries"),
            ("Entertainment", "Documentary explores the history of popular music genres and movements"),
        };

        using var writer = new StreamWriter(outputPath);
        writer.WriteLine("Label\tText");

        foreach (var (label, text) in samples)
        {
            writer.WriteLine($"{label}\t{text}");
        }

        Console.WriteLine($"Generated {samples.Count} multiclass samples at: {Path.GetFullPath(outputPath)}");
    }

    /// <summary>
    /// Generates a sample binary text classification dataset (sentiment analysis).
    /// Labels: true (positive) / false (negative)
    /// </summary>
    /// <param name="outputPath">Path to write the TSV file.</param>
    public static void GenerateBinarySample(string outputPath)
    {
        var directory = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var samples = new List<(bool Label, string Text)>
        {
            // Positive
            (true, "This product is absolutely wonderful and exceeded my expectations"),
            (true, "Great customer service and fast delivery, very satisfied"),
            (true, "The quality is excellent and the price is very reasonable"),
            (true, "I love this app, it makes my daily routine so much easier"),
            (true, "Fantastic experience from start to finish, highly recommend"),
            (true, "The food was delicious and the atmosphere was perfect"),
            (true, "Best purchase I have made this year, works perfectly"),
            (true, "The team did an amazing job delivering the project on time"),
            (true, "Really impressed with the new features and improvements"),
            (true, "Outstanding performance and reliability, five stars"),
            (true, "The course material was well organized and very informative"),
            (true, "Pleasantly surprised by how well this works out of the box"),
            (true, "My family absolutely enjoyed the vacation resort amenities"),
            (true, "The upgrade was smooth and everything works better now"),
            (true, "Superb craftsmanship and attention to detail in every aspect"),

            // Negative
            (false, "Terrible experience, the product broke after one day of use"),
            (false, "Very disappointing quality, does not match the description at all"),
            (false, "Customer support was unhelpful and rude, will not return"),
            (false, "The software is buggy and crashes constantly on my machine"),
            (false, "Waste of money, this does not work as advertised"),
            (false, "Extremely slow delivery and the package arrived damaged"),
            (false, "The worst restaurant experience I have ever had, avoid this place"),
            (false, "Completely unreliable, failed during an important presentation"),
            (false, "Poor build quality, feels cheap and flimsy in hand"),
            (false, "The update ruined everything that was working fine before"),
            (false, "Misleading advertising, the actual product looks nothing like shown"),
            (false, "Frustrating user interface that is confusing and hard to navigate"),
            (false, "The service was slow and the staff seemed disinterested"),
            (false, "Returned the item immediately, quality was below acceptable standards"),
            (false, "Disappointed with the lack of features compared to competitors"),
        };

        using var writer = new StreamWriter(outputPath);
        writer.WriteLine("Label\tText");

        foreach (var (label, text) in samples)
        {
            writer.WriteLine($"{label}\t{text}");
        }

        Console.WriteLine($"Generated {samples.Count} binary samples at: {Path.GetFullPath(outputPath)}");
    }
}
