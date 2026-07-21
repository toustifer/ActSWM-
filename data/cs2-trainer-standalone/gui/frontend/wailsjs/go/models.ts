export namespace main {
	
	export class AppConfig {
	    cs2_path: string;
	    hlae_path: string;
	    ffmpeg_path: string;
	    csdm_path: string;
	    demo_folder: string;
	    output_folder: string;
	    framerate: number;
	    width: number;
	    height: number;
	    speed: number;
	
	    static createFrom(source: any = {}) {
	        return new AppConfig(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.cs2_path = source["cs2_path"];
	        this.hlae_path = source["hlae_path"];
	        this.ffmpeg_path = source["ffmpeg_path"];
	        this.csdm_path = source["csdm_path"];
	        this.demo_folder = source["demo_folder"];
	        this.output_folder = source["output_folder"];
	        this.framerate = source["framerate"];
	        this.width = source["width"];
	        this.height = source["height"];
	        this.speed = source["speed"];
	    }
	}
	export class DemoFile {
	    filePath: string;
	    fileName: string;
	    fileSize: number;
	    modTime: string;
	    isParsed: boolean;
	    databaseId: number;
	    mapName: string;
	    roundCount: number;
	
	    static createFrom(source: any = {}) {
	        return new DemoFile(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.filePath = source["filePath"];
	        this.fileName = source["fileName"];
	        this.fileSize = source["fileSize"];
	        this.modTime = source["modTime"];
	        this.isParsed = source["isParsed"];
	        this.databaseId = source["databaseId"];
	        this.mapName = source["mapName"];
	        this.roundCount = source["roundCount"];
	    }
	}
	export class DemoRecord {
	    id: number;
	    checksum: string;
	    filePath: string;
	    fileName: string;
	    mapName: string;
	    tickRate: number;
	    duration: number;
	    totalTicks: number;
	    parsedAt: string;
	
	    static createFrom(source: any = {}) {
	        return new DemoRecord(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.checksum = source["checksum"];
	        this.filePath = source["filePath"];
	        this.fileName = source["fileName"];
	        this.mapName = source["mapName"];
	        this.tickRate = source["tickRate"];
	        this.duration = source["duration"];
	        this.totalTicks = source["totalTicks"];
	        this.parsedAt = source["parsedAt"];
	    }
	}
	export class PlayerRecord {
	    id: number;
	    demoId: number;
	    steamId: string;
	    name: string;
	    team: string;
	
	    static createFrom(source: any = {}) {
	        return new PlayerRecord(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.demoId = source["demoId"];
	        this.steamId = source["steamId"];
	        this.name = source["name"];
	        this.team = source["team"];
	    }
	}
	export class RoundRecord {
	    id: number;
	    demoId: number;
	    roundNumber: number;
	    startTick: number;
	    endTick: number;
	    winnerTeam: string;
	    winReason: string;
	
	    static createFrom(source: any = {}) {
	        return new RoundRecord(source);
	    }
	
	    constructor(source: any = {}) {
	        if ('string' === typeof source) source = JSON.parse(source);
	        this.id = source["id"];
	        this.demoId = source["demoId"];
	        this.roundNumber = source["roundNumber"];
	        this.startTick = source["startTick"];
	        this.endTick = source["endTick"];
	        this.winnerTeam = source["winnerTeam"];
	        this.winReason = source["winReason"];
	    }
	}

}

